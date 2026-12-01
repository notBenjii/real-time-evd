# =============================================================================
# W skrócie: za co odpowiada ten plik i z czym się łączy
# -----------------------------------------------------------------------------
# Ten plik uruchamia model YOLO – „sieć neuronową”, czyli program wytrenowany na
# tysiącach zdjęć, który rozpoznaje na obrazie samochody, autobusy i ciężarówki.
# Model działa przez OpenVINO (narzędzie Intela), które potrafi liczyć na
# procesorze (CPU), karcie graficznej (GPU) albo specjalnym układzie NPU.
#
# Wejście: obraz (klatka filmu). Wyjście: lista znalezionych pojazdów
# – każdy jako (prostokąt, nazwa klasy np. "car", pewność od 0 do 1).
#
# Kto z niego korzysta: src/detect.py (sprawdza, czy pod migającym światłem
# stoi pojazd) i app/streamlit_app.py (wczytanie modelu, lista urządzeń).
# Plik modelu: models/yolo11n_coco_openvino/yolo11n.xml (robi go scripts/export_model.py).
# Ustawienia: sekcja „vehicles” w config.yaml.
# =============================================================================

import cv2                               # OpenCV – zmiana rozmiaru obrazu, ramki, „NMS” (patrz niżej)
import numpy as np                       # NumPy – liczenie na tablicach liczb
import openvino as ov                    # OpenVINO – uruchamianie modelu YOLO

from src.config import project_path

# Kolor szarych pasków, którymi dopełniamy obraz do kwadratu (taki sam, jak przy trenowaniu YOLO).
PAD_COLOR = (114, 114, 114)


# Lista urządzeń, na których można uruchomić model, np. ["CPU", "GPU", "NPU", "AUTO"].
# AUTO = niech OpenVINO samo wybierze.
def available_devices():
    return [d for d in ov.Core().available_devices if d.split(".")[0] in ("CPU", "GPU", "NPU")] + ["AUTO"]


# Czy plik modelu istnieje na dysku? (True = tak, False = nie)
def model_exists(cfg):
    return project_path(cfg["model_xml"]).exists()


class VehicleDetector:
    # Konstruktor: wczytuje model z pliku i „kompiluje” go na wybrane urządzenie.
    # Kompilacja trwa chwilę, dlatego robimy ją raz, a potem tylko używamy modelu.
    def __init__(self, cfg, device=None):
        self.cfg = cfg
        self.size = cfg["input_size"]                      # model dostaje kwadrat, np. 640×640 pikseli
        # Numery klas z config.yaml, np. {2: "car", 5: "bus", 7: "truck"} (numery to ustalenie twórców YOLO).
        self.classes = {int(k): v for k, v in cfg["classes"].items()}
        core = ov.Core()
        model = core.read_model(project_path(cfg["model_xml"]))
        model.reshape([1, 3, self.size, self.size])        # 1 obraz, 3 kolory, wysokość, szerokość
        self.model = core.compile_model(model, device or cfg["device"])

    # Znajduje pojazdy na obrazie. Wyjście: [(prostokąt, nazwa klasy, pewność), …]
    # Prostokąty są w pikselach TEGO obrazu, który podano.
    def detect(self, image):
        # 1) Dopasuj obraz do kwadratu modelu (bez zniekształcania proporcji).
        square, scale, pad_x, pad_y = letterbox(image, self.size)
        # 2) Przygotuj dane tak, jak model ich oczekuje:
        #    [:, :, ::-1] = zamiana kolejności kolorów BGR → RGB,
        #    transpose = zmiana układu (najpierw kolory, potem wiersze i kolumny),
        #    / 255 = jasność z zakresu 0–255 na 0–1.
        tensor = square[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        # 3) Uruchom model. Wynik to wielka tabela „kandydatów” na obiekty.
        output = self.model(tensor)[0][0]
        detections = []
        # 4) Odczytaj z tabeli pewne pojazdy i przelicz ich prostokąty z kwadratu z powrotem na obraz.
        for box, class_id, confidence in decode(output, self.cfg["min_confidence"], self.cfg["nms_iou"],
                                                list(self.classes)):
            x0, y0, x1, y1 = box
            original = ((x0 - pad_x) / scale, (y0 - pad_y) / scale, (x1 - pad_x) / scale, (y1 - pad_y) / scale)
            detections.append((original, self.classes[class_id], confidence))
        return detections


# „Letterbox”: zmniejsza obraz tak, żeby zmieścił się w kwadracie size×size,
# a puste miejsce dopełnia szarymi paskami (jak film panoramiczny na starym telewizorze).
# Wyjście: kwadratowy obraz, skala zmniejszenia i szerokość pasków (żeby potem przeliczyć współrzędne).
def letterbox(image, size):
    height, width = image.shape[:2]
    scale = min(size / height, size / width)               # o ile zmniejszyć, żeby się zmieściło
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(image, (new_w, new_h))
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2  # // = dzielenie bez reszty
    square = cv2.copyMakeBorder(resized, pad_y, size - new_h - pad_y, pad_x, size - new_w - pad_x,
                                cv2.BORDER_CONSTANT, value=PAD_COLOR)
    return square, scale, pad_x, pad_y


# Odczytuje wynik modelu YOLO.
# Model zwraca tabelę: w kolumnach tysiące „propozycji”, w wierszach: środek x, środek y,
# szerokość, wysokość, a potem pewność dla KAŻDEJ z 80 klas (osoba, rower, samochód, …).
# Wyjście: lista (prostokąt (lewo, góra, prawo, dół), numer klasy, pewność) – tylko pewne i tylko pojazdy.
def decode(output, min_confidence, nms_iou, wanted_classes):
    scores = output[4:]                                    # wiersze z pewnościami klas
    class_ids = scores.argmax(axis=0)                      # dla każdej propozycji: najbardziej prawdopodobna klasa
    confidences = scores[class_ids, np.arange(scores.shape[1])]   # …i jej pewność
    # Zostawiamy propozycje dość pewne ORAZ będące pojazdem.
    keep = (confidences >= min_confidence) & np.isin(class_ids, wanted_classes)
    if not keep.any():
        return []
    cx, cy, w, h = output[:4, keep]
    boxes = np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)      # środek+rozmiar → lewy górny róg+rozmiar
    ids, confs = class_ids[keep], confidences[keep]
    # NMS („usuwanie dubli”): model często proponuje kilka nakładających się ramek dla jednego auta.
    # Zostawiamy najpewniejszą z każdej grupy mocno nakładających się ramek.
    chosen = cv2.dnn.NMSBoxes(boxes.tolist(), confs.tolist(), min_confidence, nms_iou)
    result = []
    for i in np.array(chosen).flatten():
        x, y, bw, bh = boxes[i]
        result.append(((x, y, x + bw, y + bh), int(ids[i]), float(confs[i])))
    return result

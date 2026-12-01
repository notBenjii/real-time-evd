# Zmiana: filtry Pre-AI w adapterze i weryfikacja YOLO (2026-12-01)

Notatka dla kolejnych osób i agentów (Claude) pracujących nad częścią A. Opisuje, **co** zmieniliśmy
w filtrach kandydatów, **dlaczego** (z pomiarami) i **czego nie ruszać** bez nowego pomiaru.

Gałąź: `feat/pre-ai` (scalana do `main` przez PR). Wszystkie liczby poniżej: prawdziwe modele zespołu
(wydanie `models-2026-12-01b`: vehicle, lightbar, COCO), domyślny `config.yaml`, cały system
(`src.pipeline.run_video.process_video`), CPU na Windows.

## Gdzie co jest

Prawie wszystko siedzi w adapterze **`src/interface/pre_ai_source.py`** (`PreAIBeaconSource`), a NIE
w rdzeniu `src/beacon_a/`. Rdzeń (tracker, scorer, flash-hold, motion-verify) liczy tory i `track_prob`;
adapter decyduje, które tory oddać kaskadzie jako kandydatów. Kolejność w `get_candidates()`:

```
tory Pre-AI -> _keep (próg, odbicia, min_flashes, max_missed_s)
            -> _roof_only (tylko dzień/zmierzch)
            -> _color_rules (amber, czerwony w nocy, crest czerwonego)
            -> _roof_score (podłoga wyniku – domyślnie WYŁĄCZONA)
            -> _confirm (poczekalnia – tylko noc)
            -> kaskada zespołu (klasyfikator cech -> YOLO -> alarm)
```

Ustawienia: `config.yaml` → sekcja `beacon_a` (klucze adaptera) oraz `detector`/`classes` (dwie zmiany
poza Pre-AI, opisane niżej). Testy: `tests/test_beacon_a.py`, `tests/test_roi_verifier_negative.py`.

## Filtry adaptera (`beacon_a.*`)

| klucz | wartość | co robi | dlaczego |
|---|---|---|---|
| `roof_only` + `roof_only_modes` | `true`, `[day, dusk]` | kandydat tylko na dachu pojazdu z detekcji pełnoklatkowej (`focus_rois`); działa tylko gdy pętla woła `set_focus_rois` | w dzień światła na drzewach, niebie, znakach dawały 80–95% fałszywych klatek. **Nie w nocy**: tam YOLO często nie widzi auta, a CI (nocny film syntetyczny) wymaga alarmu bez auta |
| `min_flashes` | `3` | tor musi mieć ≥ 3 błyski (`flash_count`), **bez wyjątku dla FFT** | 1–2 mignięcia (niebo między gałęziami, odblask przy ruchu kamery) dawały UNSURE bez kontekstu, który YOLO potwierdzało. FFT z 1–2 błysków to nie rytm |
| `max_missed_s` | `0.2` | tor niewidziany dłużej nie jest oddawany | tor po zgubieniu światła stał do 0,6 s w starej pozycji -> ramka na drodze ZA jadącym autem (25 -> 0 takich alarmów na skrzyżowaniu) |
| `amber_needs_blue_red`, `amber_near_frac` | `true`, `0.1` | pomarańczowy tylko obok niebieskiego/czerwonego kandydata | lawety, kierunkowskazy, latarnie sodowe |
| `night_red_min_purity`, `night_red_wigwag_r` | `0.45`, `-0.35` | czerwony w nocy tylko z rytmem (czystość widma / wielobłysk / wig-wag) | tylne lampy i STOP aut w nocy migają bez rytmu |
| `red_min_crest` | `1.8` | czerwony tylko jako impuls: `crest_factor` (szczyt/średnia jasności) ≥ 1.8 | tylna lampa świeci stale i bywa zasłaniana (crest 1.1–1.5), koguty wozu strażackiego 2.0–4.2. Noc: 4.5% -> 1.9% fałszywych |
| `confirm_s`, `confirm_modes`, `confirm_gap_frames` | `0.2`, `[night]`, `2` | poczekalnia: nowy tor idzie do kaskady dopiero, gdy przez 0,2 s przechodzi filtry | w nocy połowa fałszywek; **w dzień wyłączona** – kosztowała czułość (wóz strażacki 77% -> 57%), a fałszywek w dzień i tak nie było |
| `roof_min_score`, `roof_score_colors` | **`0`** (wył.), `[blue, red]` | niebieski/czerwony na dachu pojazdu dostaje co najmniej tyle (strefa UNSURE -> YOLO) | pomagało, zanim wszedł flash-hold (`19c24ea`, iigna). Z flash-hold nie daje czułości, a dokłada fałszywki – zostawione jako przełącznik |
| `white.white_modes` (w `pre_ai`) | `[day, dusk]` | białe błyski tylko w dzień/o zmierzchu | w nocy reflektory i latarnie dawały masę białych „błysków” |
| `tracking.track_window_s` (w `pre_ai`) | `1.5` | okno analizy migania | **nie skracać**: 0.9 s -> nagranie6 (noc) 9% -> 32% fałszywych, dashcam 0% -> 3% |

## Dwie zmiany poza Pre-AI (za zgodą)

1. **`detector.verify_negative_interval_s: 0.1`, `verify_negative_classes: [lightbar]`**
   (`src/inference/roi_verifier.py`). Wynik YOLO na wycinku był ważny 0,5 s per tor. Gdy model kogutów raz
   nie trafił (kogut w fazie zgaszonej), „brak koguta (require_lightbar)” blokował alarm przez 0,5 s, choć
   Pre-AI dalej oznaczał koguta (karetka: 259 z 294 odrzuceń z pamięci wyniku). Teraz wynik BEZ koguta
   sprawdzany ponownie po 0,1 s, wynik z kogutem dalej 0,5 s. Koszt ~12% FPS.
2. **`classes.roles.vehicle: [car, bus, truck]`** (było też `siren_vehicle`). `siren_vehicle` widzi
   „pojazdy” w drzewach i domach -> fałszywe dachy dla Pre-AI i fałszywy „pojazd pod kogutem” w kaskadzie.
   Dashcam w dzień 23% -> 0% fałszywych klatek, czułość bez zmian. Ramki `siren_vehicle` nadal rysowane.

## Wynik końcowy (commit `5353528`)

| film | klatki z alarmem / 1. alarm | fałszywe klatki |
|---|---|---|
| `videos/skrzyzowanie.mp4` = `downloads/nagranie.mp4` (karetka, etykieta 15,33–27 s) | 83% / 0,85 s | 0% poza etykietą |
| `nagraniestraz.mp4` (wóz strażacki + radiowóz, dzień, cały film pozytywny) | 78% / 0,83 s | – |
| `downloads/nagranie4.mp4`, `nagranie6.mp4` (noc, bez koguta) | – | 2,0% / 1,9% |
| `downloads/nagranie2.mp4` (noc, bez koguta) | – | 0% |
| `videos/nagranie2.mp4` = `downloads/nagranie1.mp4` (dashcam, dzień, bez koguta) | – | 0% |
| `videos/synthetic_night.mp4` (preset `mechanika`, smoke test CI) | alarm od 2,9 s | – |

Historia całego dnia (te same filmy, każdy commit z własnym configiem): rano (`4962158`) karetka 50% /
5,8 s i noc 15–35% fałszywych; najgorszy był `64aeb2f` (poczekalnia także w dzień: wóz strażacki 20%).

## Jak mierzyć (zanim coś zmienisz)

- Modele: `bash scripts/get_models.sh` (albo plik `evd_models_2026-12-01b.zip` z GitHub Releases).
  Bez nich domyślny config kończy się błędem „Brak modelu …/vehicle_fp16/best.xml” – nie mierz wtedy
  na samym COCO i nie wyciągaj wniosków o laptopie, wyniki są inne.
- Cały system: `process_video(film, load_config(), overrides={"output.write_video": False})`, potem
  `outputs/<film>_<czas>/frames.jsonl` (alarm per klatka) i `debug.jsonl` (każdy kandydat: strefa, powód,
  źródło YOLO `roi` / `full_frame+roi` / `cache`, wszystkie cechy toru).
- Pełnoklatkowe YOLO liczy się asynchronicznie – nie puszczaj dwóch pomiarów naraz (obciążenie CPU
  zmienia wynik). Ten sam przebieg na wolnym CPU powtarza się 1:1.
- Fałszywki oceniaj też przestrzennie (wycinki wokół alarmów), nie tylko % klatek – na filmie z
  pozytywem alarm „w przedziale” może leżeć na tylnej lampie innego auta.
- `pytest -q` (z modelami: 254 passed, 8 skipped).

## Znane problemy / co dalej

- Wóz strażacki: lampy na kabinie i nadwoziu leżą poniżej górnych 40% ramki pojazdu (ramka obejmuje
  drabinę) – kaskada (`match.top_fraction: 0.4`) część z nich odrzuca. Próba „grupy lamp na jednym
  pojeździe” w adapterze nic nie dała (kaskada i tak odrzucała) i została usunięta.
- Niebieskie fałszywki na tablicach ulic (np. „Alvarado St”) i odblaskach – żadna pojedyncza cecha nie
  oddziela ich od belki radiowozu; nie dopasowywać reguły pod jeden film.
- Parking podziemny (`luMCUg1jlHI.mp4`, świetlówki) – nie mierzony, filmu nie było lokalnie.
- `scripts/live.sh` domyślnie wymusza `require_lightbar=true` (model kogutów kolegi). Do sprawdzenia
  samego Pre-AI: `bash scripts/live.sh <film> A`.

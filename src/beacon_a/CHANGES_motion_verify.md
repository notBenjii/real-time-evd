# Zmiana: weryfikacja ruchu migającego światła (`motion-verify`)

Cel: pojedyncze mignięcia w różnych miejscach kadru dostają znacznie niższy `track_prob`
niż błyski, które **powtarzają się** i leżą na **spójnej trajektorii** (postój albo ruch jednostajny,
w układzie stabilizowanym – ruch kamery jest już odjęty).

Wszystkie miejsca w kodzie oznaczone komentarzem `[motion-verify]` (`grep -rn "motion-verify"`).

## Jak działa (wersja 2 – po teście na videos/film.mp4)

Dla każdego toru (`TrackScorer._motion_verify`, `_path_coherence`):

1. **Zapalenia przez całe życie toru**: gdy tor wraca z ciemnej fazy (`miss > 0`) i znów pasuje
   do plamy, `tracker._update_matched` zapisuje `(klatka, sx, sy)` w `TrackState.flash_pts`
   (ostatnie `mv_history_flashes`, układ stabilizowany). Licznik `flash_total` (narodziny = 1).
2. **Liczba błysków** = max(zapalenia w oknie FFT, `flash_total`). 1 błysk → `mv_single_flash_factor`
   (0.2), liniowo do 1.0 przy `mv_min_flashes` (2).
3. **Trajektoria**: przy ≥ `mv_min_points` (3) zapaleniach prosta MNK x(t), y(t) przez ich pozycje.
   `tol = mv_scale_mult * max(motion_min_scale_px, motion_size_mult * rozmiar)`,
   `coh = exp(-max(0, rms - tol) / tol)` (strefa tolerancji). Mniej punktów → `mv_coherence_prior`.
4. `motion_verif = flash_f * (mv_coherence_floor + (1 - mv_coherence_floor) * coh)`, `base_prob *= motion_verif`.

Koszt: dopasowanie prostej do ≤ 8 punktów na tor; FPS Pre-AI bez zmian (~230 FPS na 1080p).

### Historia (dlaczego wersja 2)
- v1 liczyła błyski tylko w oknie FFT 0.9 s, a prostą dopasowywała do pozycji z klatek. Na
  `film.mp4` (ambulans) kogut 1.4 Hz miał 1 błysk w oknie → kara → zdarzenie znikało; ostra
  skala (~6 px) dodatkowo karała drgania belki i hamowanie auta.

## Zmienione pliki

| Plik | Zmiana |
|------|--------|
| `flicker_analysis.py` | `Transitions.starts_on` (nowe pole z domyślną wartością) |
| `track_state.py` | `TrackState`: `flash_pts`, `flash_total`, `record_flash()`, wyniki `flashes/path_rms/motion_verif`; `TrackScorer._signal` zwraca teraz `(rising, starts_on)`; nowe `_motion_verify`, `_path_coherence`, `_line_mse`; mnożnik w `_score` |
| `tracker.py` | `_update_matched` woła `record_flash` po ciemnej fazie; snapshot przekazuje nowe pola |
| `contracts.py` | `LightTrack`: nowe pola **z domyślnymi** `flash_count`, `path_rms_px`, `motion_verification` (stary kod tworzący `LightTrack` działa bez zmian) |
| `pre_ai_config.py` | 7 nowych kluczy `mv_*` |
| `debug_view.py` | etykieta toru na klatkach `--save-debug`: dodane `fl=<błyski> mv=<mnożnik>` |
| `config.yaml` (root) | nowa grupa `beacon_a.pre_ai.motion_verify` z kluczami `mv_*` |

## Uwagi przy łączeniu (merge)

- `PreAIConfig` waliduje komplet kluczy: kto ma własny `config.yaml`, musi dopisać grupę
  `motion_verify` (inaczej `KeyError: brakuje ['mv_...']`).
- Kto wywołuje `TrackScorer._signal` bezpośrednio – zwraca teraz krotkę.
- Wyłączenie efektu bez zmian w kodzie: `mv_single_flash_factor: 1.0`, `mv_coherence_floor: 1.0`.
- Strojenie: wolne koguty (< ~1.5 Hz) mogą mieć 1 błysk w oknie 0.9 s – wtedy zwiększ
  `track_window_s` albo podnieś `mv_single_flash_factor`.

## Weryfikacja (2026-12-01, tylko beacon_a)

- `pytest tests/test_beacon_a.py tests/test_pre_ai_source.py`: 46 passed, 1 skipped.
- `run_standalone videos/film.mp4` (1080p, 811 klatek, prawdziwy ambulans):

| Wersja | Zdarzenia | FPS Pre-AI |
|---|---|---|
| bez weryfikacji | 2 (evt1 czerwony 0.50 s, evt2 niebieski 0.77 s) | ~235 |
| v1 | 1 (evt1 tylko 0.07 s) – regresja | ~236 |
| v2 (obecna) | 2 (0.50 s, 0.73 s) – jak bez weryfikacji | ~228–239 |

- Syntetyka: pojedyncze odległe mignięcia → 0 (tak było już wcześniej). Rytm 3 Hz z losową
  pozycją w promieniu ~35 px prawie niekarany (max 0.95), bo tolerancja ustawiona pod prawdziwy film.
- Brak filmu z fałszywymi alarmami – nie zmierzono, ile FP nowa weryfikacja usuwa.

---

# Zmiana: film debug (`debug-video`)

Miejsca w kodzie oznaczone `[debug-video]`.

```bash
python -m src.beacon_a.run_standalone videos/film.mp4 --save-video src/beacon_a/debug_output/film_debug.mp4
```

| Plik | Zmiana |
|------|--------|
| `debug_view.py` | nowe `write_debug_video()` + `_render_frames()`: osobne przejście po filmie (PyAV → `PreAIPipeline.process_bgr` → `make_packet` dla KAŻDEJ klatki, także P < progu → `render_debug_frame` → `cv2.VideoWriter`, kodek `mp4v`, opcjonalnie `beacon_a.debug.video_fourcc`) |
| `run_standalone.py` | flaga `--save-video PLIK.mp4`, funkcja `_save_video()` uruchamiana po tabeli zdarzeń |

Uwagi:
- Drugie przejście nie zmienia statystyk ani tabeli zdarzeń z pierwszego. Klatki robocze są tu
  skalowane przez `cv2.resize` (ścieżka `process_bgr`), a nie swscale, więc wartości P mogą się minimalnie różnić.
- Koszt: `film.mp4` (811 klatek 1080p) → ~38 s, plik ~40 MB.
- Nieruszony `--save-debug` (JPG) działa jak wcześniej; można łączyć obie flagi.

---

# Zmiana: reakcja od pierwszego błysku (`motion-verify` v3, 2026-12-01)

Wymaganie: wykrywać już od pojedynczego mignięcia, potem zwiększać score z każdym kolejnym.

| Plik | Zmiana |
|------|--------|
| `track_state.py` | `TrackState.since_flash` (klatki od ostatniego zapalenia); `TrackScorer._freq_factor()`: zanim znana jest częstotliwość, 1. i 2. błysk dostają `mv_first_flash_score` zamiast 0; w `_motion_verify` kara `mv_single_flash_factor` działa dopiero, gdy 2. błysk nie przyszedł przez `mv_isolated_after_s` |
| `pre_ai_config.py`, `config.yaml` | nowe `mv_isolated_after_s: 0.8`, `mv_first_flash_score: [0.5, 0.75]` |

## Pomiar czasu reakcji (film.mp4, `process_bgr`, klatka pierwszego przekroczenia progu)

| | P≥0.1 | P≥0.3 | P≥0.5 | P≥0.8 |
|---|---|---|---|---|
| karetka czerwony – oryginał (git HEAD) | 594 | 602 | 630 | 632 |
| karetka czerwony – obecna wersja | 595 | 605 | 630 | 632 |
| karetka niebieski – oryginał / obecna | 746 | 746 | 746 | 749 |

Wniosek: weryfikacja ruchu nie spowalnia reakcji (mv = 0.92–1.0 dla młodych torów). Powolny start
(~0.5–1 s) wynika z ISTNIEJĄCYCH czynników: dojrzałość toru (`maturity_window_frac`, ~14 klatek),
`purity_warmup_factor` 0.6, niska jakość/wygląd małych odległych lamp.

Syntetyka (3 Hz): pojedyncze mignięcie daje teraz P≈0.18 od razu, potem spada (wcześniej 0 cały czas);
stały / jadący kogut – czasy przekroczeń 0.3 i 0.8 bez zmian.

## Problem: 15. sekunda film.mp4 – naprawiony kanałem `white` (sekcja niżej)

Karetka miga od ~klatki 455, ale błyski są BIAŁE (dzień, daleko, prześwietlenie): skok jasności
140–210, a skok nadmiaru koloru tylko ~20 (szum ~10, próg bramki `gate_jump_thr` 55). Cała kaskada
(bramka, plamy, tory) szuka nasyconego niebieskiego/czerwonego/pomarańczowego, więc tego nie widzi.
Weryfikacja ruchu nie ma tu wpływu (klatki odrzuca bramka Etapu 1).

---

# Zmiana: białe (prześwietlone) błyski (`white-flash`, 2026-12-01)

Na nagraniach (dzień, odległość, kompresja) koguty robią się w dużej mierze BIAŁE: skok jasności
140–210, nadmiar koloru ~20 – kanały blue/red/amber ich nie widziały. Miejsca w kodzie: `[white-flash]`.

## Jak działa

Nowy moduł `white_flash.py` – `WhiteFlashMap`, liczona na KAŻDEJ klatce przed bramką:
1. piksel jasny (`V ≥ white_v_min` 230) i mało nasycony (`S ≤ white_s_max` 110),
2. jaśniejszy od WOLNEGO tła o `≥ white_delta` (45); tło rośnie powoli (`white_bg_alpha`), spada od razu,
3. **zapalał się wielokrotnie w tym samym miejscu** (otoczenie 3×3): licznik zapaleń z zanikiem
   `white_repeat_decay` (0.97/klatkę) ≥ `white_repeat_min` (2.7, czyli ~3–4 błyski).
   Jadące białe auto, chrom, linie na jezdni odsłaniane przez auto – zapalają piksel raz lub dwa.

Maska otwiera bramkę Etapu 1 (`white_gate_min_px`) i staje się poświatą koloru `WHITE` (indeks 3)
w Etapie 2 – dalej zwykły tor, rytm, weryfikacja ruchu i ocena. Biała plama z nasyconą poświatą
blue/red/amber obok to rdzeń kolorowej lampy → pomijana (ma swój tor).

## Zmienione pliki

| Plik | Zmiana |
|------|--------|
| `white_flash.py` | NOWY – `WhiteFlashMap` |
| `pre_ai_config.py` | `WHITE = 3`, `COLORS`/`COLOR_KEYS` z `white`; klucze `white_*` |
| `contracts.py` | `LightColor`/`COLOR_NAMES` z `"white"`, kategoria `emergency_high` (typy zespołu w `src/types.py` już mają `white`) |
| `gate.py` | `step(roi, extra_flash=False)` – zewnętrzny błysk też otwiera bramkę |
| `pre_ai_pipeline.py` | tworzy `WhiteFlashMap`, przekazuje wynik do bramki i maskę do trackera |
| `tracker.py` | `update(..., white_mask=None)` → `blobs.prepare` |
| `blobs.py` | `halo` ma 4 kanały; `prepare(..., white_mask)`; ścieżka WHITE w `_build_masks`, `sample` (bez rdzenia), `_colored_near` |
| `track_state.py` | `_quality`: dla WHITE składnik nasycenia = 1.0 (biały z definicji nienasycony) |
| `config.yaml` | grupa `white`; `white` w `freq_turn_score` (0.3), `color_frame_weight` (1.0), `debug.colors` |
| `tests/test_beacon_a.py` | `test_white_washed_out_strobe_detected`, `test_white_passing_car_ignored` |

## Wyniki (film.mp4, tylko beacon_a)

| | przed white | z white |
|---|---|---|
| maks. P przed karetką (kl. 0–440) | 0.08 | 0.16 |
| karetka miga od kl. ~455: pierwsze P ≥ 0.8 | kl. 632 (21 s) | **kl. 498 (16.6 s)** |
| zdarzenia `run_standalone` | 2, od kl. 644 | 5, od kl. 498 – wszystkie w czasie migania karetki |
| FPS Pre-AI (1080p) | ~235 | ~125 |

Strojenie (sweep na film.mp4): `white_v_min` 200 → FP do 0.57 (linie na jezdni, chrom aut);
`white_repeat_decay` 0.95 → syntetyczny kogut 3 Hz wykrywany dopiero po ~7 błyskach;
`color_frame_weight.white` 0.85 → karetka nie przekraczała 0.8.

Ograniczenia:
- biały kanał z natury potrzebuje ~3 błysków w tym samym miejscu (pojedynczy biały błysk = nie do
  odróżnienia od odblasku) – kolorowe kanały nadal reagują od 1. błysku,
- dostrojone na JEDNYM filmie (dzień) – w nocy (reflektory) i dashcamie (ruch kamery) niesprawdzone;
  wyłączenie: `white_enabled: false`.
- FPS spada ~2× (HSV + maska na każdej klatce); nadal ~4× szybciej niż czas rzeczywisty.

---

# Zmiana: pamięć wyniku toru (`flash-hold`, 2026-12-01)

Problem (film.mp4, 23–24 s): karetka stoi, belka częściowo zasłonięta – lampa miga nieregularnie ~1.2–2.3 Hz.
Tor był śledzony cały czas (11 → 21 błysków), ale track_prob skakał 0.01–0.58, bo okno FFT (1.5 s) nie
znajdowało rytmu. Kandydat wypadał (strefa NO), alarm gasł. Fazy AI (YOLO) zawsze potwierdzały pojazd.

Rozwiązanie (`TrackScorer._flash_hold`): tor, który raz miał wynik ≥ `fh_arm`, dostaje pamięć wyniku –
każde nowe zapalenie podnosi ją o `fh_step·(fh_cap − pamięć)`, między błyskami zanika (`fh_decay_per_s`),
po `fh_gap_s` bez błysku znika. Tylko w trybach `fh_modes` (dzień/zmierzch) – w nocy podbijała neony.

| Plik | Zmiana |
|------|--------|
| `track_state.py` | `TrackState.held`, `held_flashes`; `TrackScorer._flash_hold`, `hold_gap_frames`, `hold_decay`, `hold_active` |
| `tracker.py` | `update`: `scorer.hold_active = light_mode in cfg.fh_modes` |
| `pre_ai_config.py`, `config.yaml` | grupa `flash_hold`: `fh_enabled, fh_modes, fh_arm, fh_step, fh_cap, fh_decay_per_s, fh_gap_s` |
| `tests/test_beacon_a.py` | `test_flash_hold_grows_with_each_flash_and_survives_weak_fft_window`, `test_flash_hold_needs_arming_and_stops_with_flashing` |

Pomiar – cały projekt (`run_video --no-video`), % klatek z alarmem:

| nagranie | przed | po |
|---|---|---|
| film.mp4 – pierwszy alarm (karetka miga od ~15 s) | 18.4 s | **16.3 s** |
| film.mp4 – klatki z alarmem / przerwy | 211 / 3 | **291 / 3 (krótsze; 22.5–23.6 s domknięta)** |
| 4xGBYX41_AE (noc) | 2.5% | 2.5% |
| 7W_P0cf2sDw (noc) | 8.7% | 7.9% |
| BMNl1NpgzAg (noc/zmierzch) | 18.5% | 20.3% |
| a_TudWdp6XM | 2.0% | 2.0% |
| qOVbTVjGxpY (dzień) | 2.9% | 5.3% (te same 2 zdarzenia, dłuższe) |

Bez `fh_modes` (także noc): BMNl 36%, 7W 13%, 4xGB 6.6% – dlatego ograniczenie do dnia/zmierzchu.

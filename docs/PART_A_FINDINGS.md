# Część A (Pre-AI) – pomiary i propozycje (2026-12-01)

Narzędzie: `python scripts/eval_part_a.py videos/skrzyzowanie.mp4 videos/nagranie2.mp4 [--set pole=wartość]`
– mierzy SAMĄ część A na oznaczonych nagraniach (`labels/`): czas do 1. kandydata, czułość klatek,
odsetek fałszywych klatek, tryb oświetlenia. Każdą zmianę w `src/beacon_a/` da się tak sprawdzić w minutę.

Nagrania testowe: `skrzyzowanie.mp4` (kamera miejska 1080p, karetka, kogut miga 15,3–27,0 s) i
`nagranie2.mp4` (dashcam 1024x576, słoneczny dzień, BRAK koguta – trudny negatyw).

## Zmienione u nas configiem (bez zmian w kodzie części A)

`config.yaml` → `beacon_a.pre_ai`:

| pole | było | jest | efekt |
|---|---|---|---|
| `proc_width` | 640 | **960** | czułość na karetce 23% → 43% klatek (próg 0,3), 11% → 25% (0,5); fałszywe +3 pkt; FPS całości 441 → 356 (Mac CPU) |
| `luma_day` | 160 | **100** | dzienne nagrania (jasność pasa drogi 110–133) były „zmierzchem”; teraz „day”; fałszywe na nagraniu2 −3 pkt |

Propozycja: przenieść te wartości jako domyślne do `PreAIConfig`.

## Wymaga zmian w kodzie części A

1. **Białe stroboskopy – największa luka.** Na skrzyżowaniu kogut od 15,3 s błyska na BIAŁO
   (białe stroboskopy, w dzień prześwietlone). Etap 1 (`FastPixelGate`) reaguje tylko na skok
   nadmiaru koloru (B−R, R−max(G,B), amber), więc biały błysk jest niewidoczny: bramka odrzuca
   WSZYSTKIE klatki 14,6–19,0 s (`flash_px = 0`, skok nadmiaru 10–30 przy progu 55). Pierwszy
   kandydat dopiero ~4,7 s po początku migania. Specyfikacja wymaga koloru białego.
   Pomysł: kanał „white” = skok jasności V rdzenia (bez nadmiaru koloru) + analiza migania toru;
   odróżnianie od reflektorów (nie migają) i odbić słońca (nieregularne, zgrane z ruchem kamery).
2. **Migotanie od przesłaniania.** Na nagraniu2 (dashcam, brak koguta) przy progu 0,3 kandydaci są
   w ~68% klatek: zaparkowane czerwone auta zasłaniane przez przesuwające się drzewa „migają”.
   Takie migotanie jest nieregularne (niska `spectral_purity`) i skorelowane z ruchem kamery
   (`ego_dx`) – część A ma te dane, ale nie obniża za to `track_prob`.
3. **Kalibracja `track_prob`.** Karetka na skrzyżowaniu prawie nigdy nie przekracza 0,8, a drzewa
   na nagraniu2 przekraczają 0,5 w ~40% klatek – margines między kogutem a podróbką jest za mały.

## Jak sprawdzać

```bash
python scripts/eval_part_a.py videos/skrzyzowanie.mp4 videos/nagranie2.mp4                 # obecny config
python scripts/eval_part_a.py videos/skrzyzowanie.mp4 videos/nagranie2.mp4 --set gate_jump_thr=40
```
Cel: na skrzyżowaniu 1. kandydat < 1 s od 15,3 s, na nagraniu2 fałszywe < 5% przy progu 0,5.

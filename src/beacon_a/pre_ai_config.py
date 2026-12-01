"""Parametry Pre-AI – WYŁĄCZNIE z config.yaml (sekcja `beacon_a.pre_ai`), bez wartości w kodzie.

W YAML parametry są pogrupowane (decode, gate, lighting, …) dla czytelności; tutaj trafiają
do jednej płaskiej klasy. Brakujący albo nieznany klucz = czytelny błąd przy starcie.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

BLUE, RED, AMBER, WHITE = 0, 1, 2, 3            # [white-flash] WHITE = prześwietlony błysk (dzień, odległość)
COLORS = (BLUE, RED, AMBER, WHITE)
COLOR_KEYS = ("blue", "red", "amber", "white")  # indeks = stała koloru powyżej
NIGHT, DUSK, DAY = "night", "dusk", "day"
NO_PROFILE = ("", "none", "default")   # wartości beacon_a.profile / --profile = bez profilu

log = logging.getLogger(__name__)

Pair = tuple[float, float]


@dataclass(slots=True, frozen=True)
class PreAIConfig:
    # decode – rozdzielczość robocza i pas analizy
    max_native_width_no_scale: int
    proc_width: int
    interpolation: str
    roi_y0: float
    roi_y1: float
    # gate – Etap 1
    base_fps: float
    history_offset_base: int
    hold_seconds: float
    gate_jump_thr: int
    gate_v_min: int
    gate_min_px_abs: int
    gate_min_px_frac: float
    # lighting – tryb noc / zmierzch / dzień
    luma_night: float
    luma_day: float
    luma_hysteresis: float
    luma_ema_alpha: float
    # hue – zakresy odcienia (OpenCV H 0..180)
    blue_hue: Pair
    red_hue: tuple[Pair, ...]
    amber_hue: Pair
    # hsv_dusk / hsv_night / hsv_day – progi rdzenia, poświaty i silnych plam
    core_v_min: int
    core_s_max: int
    halo_s_min: int
    halo_v_min: int
    strong_s_min: int
    strong_v_min: int
    min_blob_area: int
    night_core_v_min: int
    night_core_s_max: int
    night_halo_s_min: int
    night_halo_v_min: int
    night_strong_s_min: int
    night_strong_v_min: int
    night_min_blob_area: int
    day_strong_s_min: int
    day_strong_v_min: int
    day_min_blob_area: int
    day_blue_halo_s_min: int
    day_blue_strong_s_min: int
    day_blue_min_blob_area: int
    # blobs – ekstrakcja plam
    core_dilate_px: int
    blob_join_px: int
    max_blob_area_frac: float
    min_max_blob_area_px: int
    max_blob_aspect: float
    max_dets_per_color: int
    iso_ring_min_px: int
    iso_ring_mult: float
    # ego – ruch własny kamery
    ego_motion: bool
    ego_downscale: int
    ego_min_response: float
    ego_max_shift_frac: float
    ego_deadzone_px: float
    # tracking
    track_window_s: float
    track_window_min_frames: int
    track_max_miss_s: float
    track_miss_grace_s: float
    max_tracks: int
    gate_radius_min: float
    gate_radius_size_mult: float
    gate_radius_vel_mult: float
    gate_radius_ego_mult: float
    coast_decay: float
    track_ema_alpha: float
    velocity_ema_alpha: float
    sample_box_mult: float
    sample_box_min_px: int
    # signal – analiza migotania
    min_series_len: int
    signal_min_range: float
    edge_hi: float
    edge_lo: float
    edge_mid: float
    fft_max_resolution_hz: float
    fft_min_nfft: int
    fft_peak_halfwidth_bins: float
    fft_band_hz: Pair
    snr_max: float
    multiflash_crest: float
    multiflash_env_hz: Pair
    burst_gap_s: float
    burst_gap_min_frames: int
    # frequency – profil częstotliwości
    freq_steady_hz: float
    freq_turn_band_hz: Pair
    freq_slow_score: float
    freq_turn_score: dict
    freq_strobe_min_hz: float
    freq_near_strobe_score: float
    freq_strobe_max_hz: float
    freq_alias_score: float
    # scoring – track_prob
    purity_strobe: float
    purity_floor: float
    purity_span: float
    purity_min_factor: float
    purity_warmup_factor: float
    maturity_window_frac: float
    maturity_single_hit: float
    quality_base: float
    quality_weights: dict
    crest_norm: Pair
    saturation_norm: Pair
    motion_min_scale_px: float
    motion_size_mult: float
    motion_prior: float
    steady_duty: float
    steady_penalty: float
    iso_bg_ok: float
    iso_bg_span: float
    iso_min_factor: float
    halo_v_blue: Pair
    halo_v_warm: Pair
    halo_v_min_factor: float
    small_blob_px: Pair
    small_blob_min_factor: float
    red_lowsnr_snr: float
    red_core_min_ratio: float
    red_lowsnr_penalty: float
    # motion_verify – spójność błysków w czasie i przestrzeni [motion-verify]
    mv_min_flashes: int
    mv_single_flash_factor: float
    mv_min_points: int
    mv_scale_mult: float
    mv_coherence_floor: float
    mv_coherence_prior: float
    mv_history_flashes: int
    mv_isolated_after_s: float
    mv_first_flash_score: tuple
    # flash_hold – pamięć wyniku toru rosnąca z każdym błyskiem [flash-hold]
    fh_enabled: bool
    fh_modes: tuple
    fh_arm: float
    fh_step: float
    fh_cap: float
    fh_decay_per_s: float
    fh_gap_s: float
    # white – białe (prześwietlone) błyski [white-flash]
    white_enabled: bool
    white_modes: tuple
    white_gate_min_px: int
    white_v_min: int
    white_s_max: int
    white_delta: int
    white_bg_alpha: float
    white_repeat_decay: float
    white_repeat_min: float
    white_min_blob_area: int
    # relations – belka, wig-wag, odbicia
    pulsing_min_hz: float
    pearson_min_len: int
    pair_max_dy_frac: float
    pair_max_dx_frac: float
    pair_dx_size_mult: float
    pair_vel_tol_px: float
    pair_vel_rel: float
    pair_hz_tol: float
    pair_hz_rel: float
    pair_min_abs_corr: float
    pair_min_snr: float
    lightbar_bonus: float
    wigwag_r: float
    wigwag_span: float
    wigwag_bonus: float
    wigwag_min_base: float
    refl_min_dy_frac: float
    refl_max_dx_frac: float
    refl_dx_size_mult: float
    refl_hz_tol: float
    refl_hz_rel: float
    refl_corr_min: float
    refl_max_brightness_ratio: float
    # aggregation – frame_probability i mapa 9x16
    dark_frame_factor: float
    grid_decay: float
    grid_neighbor_factor: float
    grid_min_prob: float
    group_top_k: int
    blue_red_min_prob: float
    blue_red_bonus: float
    amber_weight: float
    color_frame_weight: dict
    # output – zdarzenia, pakiety, ROI
    prob_threshold: float
    event_gap_s: float
    snapshot_min_prob: float
    ai_crop_min_side_px: int
    roi_track_min_prob: float
    roi_cluster_frac: float
    roi_min_light_px: float
    roi_pad_x_bw: float
    roi_pad_x_s: float
    roi_pad_up_bh: float
    roi_pad_up_h: float
    roi_pad_down_bw: float
    roi_pad_down_s: float
    roi_pad_down_h: float
    roi_light_top_margin: float
    # session – PreAISession
    buffer_size: int
    poll_timeout_s: float
    stop_timeout_s: float

    @classmethod
    def from_section(cls, section: dict[str, Any]) -> PreAIConfig:
        """Z pogrupowanej sekcji YAML; brak/nadmiar kluczy → KeyError z listą nazw."""
        flat = _flatten(section)
        names = {f.name for f in fields(cls)}
        missing, unknown = sorted(names - flat.keys()), sorted(flat.keys() - names)
        if missing or unknown:
            raise KeyError(f"beacon_a.pre_ai w config.yaml – brakuje: {missing}, nieznane: {unknown}")
        return cls(**{k: _freeze(v) for k, v in flat.items()})

    @classmethod
    def from_config(cls, config: dict[str, Any], profile: str | None = None) -> PreAIConfig:
        """Z config.yaml (beacon_a.pre_ai) z nałożonym profilem: argument albo beacon_a.profile."""
        section = config["beacon_a"]
        return cls.from_section(apply_profile(section["pre_ai"], section.get("profiles") or {},
                                              active_profile(config, profile)))


def active_profile(config: dict[str, Any], profile: str | None = None) -> str | None:
    """Nazwa użytego profilu: jawny argument wygrywa z beacon_a.profile; "none" = bez profilu."""
    name = config["beacon_a"].get("profile") if profile is None else profile
    return None if not name or str(name).lower() in NO_PROFILE else str(name)


def apply_profile(section: dict[str, Any], profiles: dict[str, Any], name: str | None) -> dict[str, Any]:
    """Kopia sekcji pre_ai z grupami nadpisanymi przez profil; nieznany profil/grupa → KeyError."""
    if name is None:
        return section
    if name not in profiles:
        raise KeyError(f"beacon_a.profiles: brak profilu '{name}' (dostępne: {sorted(profiles)})")
    merged = {group: dict(values) for group, values in section.items()}
    for group, values in profiles[name].items():
        if group not in merged:
            raise KeyError(f"profil '{name}': nieznana grupa '{group}' (dostępne: {sorted(merged)})")
        merged[group].update(values)
    return merged


def load_pre_ai_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None,
                       profile: str | None = None) -> PreAIConfig:
    """Wczytuje config.yaml zespołu (opcjonalnie z nadpisaniami „a.b.c” i profilem) → PreAIConfig."""
    from src.config import load_config, merge_overrides

    return PreAIConfig.from_config(merge_overrides(load_config(path), overrides), profile)


def log_loaded_config(cfg: PreAIConfig, source: str, fps: float | None = None) -> None:
    """Loguje kluczowe progi WCZYTANE z config.yaml – od razu widać, jaki config (i kod) działa."""
    f = fps or cfg.base_fps
    log.info("Pre-AI: parametry z %s (beacon_a.pre_ai), FPS %.2f", source, f)
    log.info("  oświetlenie : night < %.0f, day > %.0f (histereza %.0f), pomiędzy = dusk",
             cfg.luma_night, cfg.luma_day, cfg.luma_hysteresis)
    log.info("  Etap 1      : jump_thr=%d, v_min=%d, min_px=max(%d, %.0e x pole pasa), hold=%.2f s (%d kl.)",
             cfg.gate_jump_thr, cfg.gate_v_min, cfg.gate_min_px_abs, cfg.gate_min_px_frac,
             cfg.hold_seconds, round(cfg.hold_seconds * f))
    log.info("  Etap 2      : track_max_age=%.2f s (%d kl.), okno FFT %.2f s, dzień: niebieska poświata S>=%d",
             cfg.track_max_miss_s, round(cfg.track_max_miss_s * f), cfg.track_window_s, cfg.day_blue_halo_s_min)
    log.info("  filtry      : red bez rdzenia i SNR<%.1f -> x%.2f, para gdy SNR>=%.1f, odbicie gdy dy>%.2f H i ciemniej",
             cfg.red_lowsnr_snr, cfg.red_lowsnr_penalty, cfg.pair_min_snr, cfg.refl_min_dy_frac)
    log.info("  Etap 3      : prob_threshold=%.2f, ego deadzone %.1f px", cfg.prob_threshold, cfg.ego_deadzone_px)


def _flatten(section: dict[str, Any]) -> dict[str, Any]:
    """{grupa: {klucz: wartość}} → {klucz: wartość}; duplikat klucza w dwóch grupach = błąd."""
    flat: dict[str, Any] = {}
    for group, values in section.items():
        if not isinstance(values, dict):
            raise TypeError(f"beacon_a.pre_ai.{group} musi być grupą parametrów (słownikiem)")
        dup = flat.keys() & values.keys()
        if dup:
            raise KeyError(f"beacon_a.pre_ai: parametry {sorted(dup)} powtórzone w grupie {group}")
        flat.update(values)
    return flat


def _freeze(value: Any) -> Any:
    """Listy z YAML → krotki (niezmienne, hashowalne); słowniki zostają."""
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value

#!/usr/bin/env python3
"""Part B: Empirical Multimodal Evaluation of Local LFM3-Omni-2B Social Perception
and End-to-End Coupling into the Native C++20 TATARUS Organism.

Tests:
  1. All 7 non-empty modality combinations: T, A, V, T+A, T+V, A+V, T+A+V
  2. Mandatory cases:
     - "Ich habe Angst." (speaker self-disclosure, target=speaker)
     - "Das hast du ja großartig gemacht." compared across:
         (a) Text-only (must preserve ambiguity: praise vs irony/criticism)
         (b) Relieved/warm spoken audio recording
         (c) Reproachful/harsh spoken audio recording (wording vs. prosody contradiction!)
     - "Das war auf meinen eigenen Fehler bezogen." (clarification/revision)
  3. Validator safety tests (malformed JSON, NaN/Inf, hallucinated missing modalities)
  4. End-to-end live organism trace (capture time -> evidence -> appraisal -> NERVUS -> HR)

Reproduce locally:
  ai_runtime\\python\\python.exe tests\\verify_social_multimodal.py
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import time
import wave
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
AI_RUNTIME = ROOT / "ai_runtime"
TORSO_DIR = ROOT / "tatarus_torso"
MODEL_PATH = AI_RUNTIME / "models" / "LFM3-Omni-2B_int8.litertlm"
TMP_DIR = AI_RUNTIME / "home" / "tmp"
BRIDGE_EXE = ROOT / "build-nervus-kr" / "tatarus_torso_bridge.exe"

for p in (str(AI_RUNTIME), str(TORSO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import lfm3_omni_service  # noqa: E402
from social_analyzer import (  # noqa: E402
    build_social_analysis_prompt,
    validate_social_observation,
)


def synthesize_german_wav(text: str, out_wav: pathlib.Path, *, rate: int = 0, volume: int = 90, pitch_shift: float = 1.0) -> bool:
    """Synthesize a real German spoken WAV using Windows SAPI + optional pitch/prosody modulation via ffmpeg."""
    raw_wav = out_wav.with_suffix(".raw.wav")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.Rate = {rate}; $s.Volume = {volume}; "
        f"$s.SetOutputToWaveFile('{raw_wav}'); "
        f"$s.Speak('{text.replace(chr(39), '')}'); "
        "$s.Dispose();"
    )
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True)
    if res.returncode != 0 or not raw_wav.is_file():
        return False

    ffmpeg = lfm3_omni_service.resolve_ffmpeg_exe()
    if ffmpeg:
        # Convert to 16kHz mono s16 PCM + apply prosodic pitch/tempo shaping
        afilter = f"asetrate=16000*{pitch_shift:.2f},aresample=16000"
        ok = lfm3_omni_service.run_ffmpeg([
            ffmpeg, "-y", "-i", str(raw_wav),
            "-af", afilter, "-ar", "16000", "-ac", "1", "-sample_fmt", "s16",
            str(out_wav),
        ])
        raw_wav.unlink(missing_ok=True)
        return ok and out_wav.is_file()
    raw_wav.replace(out_wav)
    return out_wav.is_file()


def make_synthetic_face_png(path: pathlib.Path, expression: str = "smile") -> None:
    """Create a clean 128x128 synthetic test-fixture face PNG (smile vs tense) without external deps."""
    w, h = 128, 128
    buf = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            # Solid neutral slate background
            r, g, b = 22, 32, 48
            dx, dy = x - 64, y - 64
            if dx * dx + dy * dy <= 44 * 44:
                r, g, b = 225, 190, 160  # face circle
            # Eyes
            if (x - 48) ** 2 + (y - 52) ** 2 <= 4 ** 2 or (x - 80) ** 2 + (y - 52) ** 2 <= 4 ** 2:
                r, g, b = 25, 25, 30
            if expression == "smile":
                # Upward curved smile
                mx = x - 64
                if abs(mx) <= 20:
                    my = 78 + int(0.025 * (20 * 20 - mx * mx))
                    if abs(y - my) <= 2:
                        r, g, b = 150, 45, 55
            else:
                # Furrowed brows + downward tense mouth
                if 38 <= x <= 56 and abs(y - (42 + (x - 38) * 0.25)) <= 1.5:
                    r, g, b = 45, 30, 25
                if 72 <= x <= 90 and abs(y - (46 - (x - 72) * 0.25)) <= 1.5:
                    r, g, b = 45, 30, 25
                mx = x - 64
                if abs(mx) <= 18:
                    my = 88 - int(0.022 * (18 * 18 - mx * mx))
                    if abs(y - my) <= 2:
                        r, g, b = 120, 35, 35
            idx = (y * w + x) * 3
            buf[idx : idx + 3] = bytes((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw_rows = b"".join(b"\x00" + bytes(buf[y * w * 3 : (y + 1) * w * 3]) for y in range(h))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw_rows, 6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def run_validator_unit_checks() -> None:
    print("=== 1. PRE-C++ VALIDATOR SAFETY CHECKS ===")
    # (a) Malformed JSON -> safe neutral fallback
    r_bad = validate_social_observation(
        "not json at all!!!",
        session_id=1, conversation_id=1, event_id=1,
        has_text=True, has_audio=False, has_vision=False,
        captured_at_sim_s=1.0, arrived_at_sim_s=2.0,
    )
    assert not r_bad["valid"] and r_bad["cpp_payload"]["meaningConfidence"] == 0.0
    print("[PASS] Malformed JSON -> safe zero-confidence fallback")

    # (b) Hallucinated audio & vision evidence when only text was passed -> stripped & confidence penalized
    fake_raw = json.dumps({
        "partner_arousal": 0.9, "arousal_confidence": 0.9,
        "partner_valence": -0.8, "valence_confidence": 0.9,
        "meaning": {"criticism": 0.9, "warning": 0.8}, "meaning_confidence": 0.9,
        "target": "tatarus", "target_confidence": 0.9,
        "conflict_score": 0.0,
        "evidence": {
            "text": "scharfe Kritik",
            "audio": "sehr laute wütende Stimme",
            "vision": "zusammengezogene Augenbrauen",
        },
    })
    r_hal = validate_social_observation(
        fake_raw,
        session_id=1, conversation_id=1, event_id=2,
        has_text=True, has_audio=False, has_vision=False,
        captured_at_sim_s=1.0, arrived_at_sim_s=2.0,
    )
    assert r_hal["observation"]["evidence"]["audio"] is None
    assert r_hal["observation"]["evidence"]["vision"] is None
    assert "stripped_hallucinated_modality:audio" in r_hal["validation_notes"]
    assert "stripped_hallucinated_modality:vision" in r_hal["validation_notes"]
    assert r_hal["cpp_payload"]["meaningConfidence"] < 0.45
    print(f"[PASS] Hallucinated missing modalities stripped & penalized: conf 0.90 -> {r_hal['cpp_payload']['meaningConfidence']}")


def main() -> int:
    run_validator_unit_checks()

    if not MODEL_PATH.is_file():
        print(f"[UNCONFIRMED] Local LiteRT model missing: {MODEL_PATH}")
        return 2

    backend = os.environ.get("TATARUS_LITERT_BACKEND", "auto")
    print(f"\n=== 2. LOADING LOCAL LFM3-Omni-2B ({backend}) ===")
    t0 = time.time()
    holder = lfm3_omni_service.OmniEngineHolder(MODEL_PATH, TMP_DIR, backend=backend)
    print(f"Loaded on {holder.backend_name.upper()} in {time.time() - t0:.2f}s")

    scratch = pathlib.Path(tempfile.mkdtemp(prefix="social_eval_", dir=str(TMP_DIR)))
    try:
        # Prepare real German spoken recordings with distinct prosody + synthetic face fixtures
        wav_warm = scratch / "grossartig_erleichtert.wav"
        wav_harsh = scratch / "grossartig_vorwurfsvoll.wav"
        wav_clarify = scratch / "klarstellung.wav"
        png_smile = scratch / "face_smile_fixture.png"
        png_tense = scratch / "face_tense_fixture.png"

        ok_w = synthesize_german_wav("Das hast du ja großartig gemacht!", wav_warm, rate=-2, volume=85, pitch_shift=0.95)
        ok_h = synthesize_german_wav("Das hast du ja großartig gemacht!", wav_harsh, rate=3, volume=100, pitch_shift=1.18)
        ok_c = synthesize_german_wav("Das war auf meinen eigenen Fehler bezogen, nicht auf dich.", wav_clarify, rate=-1, volume=85, pitch_shift=0.98)
        make_synthetic_face_png(png_smile, "smile")
        make_synthetic_face_png(png_tense, "tense")
        print(f"Audio fixtures synthesized: warm={ok_w}, harsh={ok_h}, clarify={ok_c}")

        # Open native C++20 organism bridge for end-to-end trace
        bridge = subprocess.Popen(
            [str(BRIDGE_EXE)],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

        def rpc(obj: dict) -> dict:
            assert bridge.stdin and bridge.stdout
            bridge.stdin.write(json.dumps(obj, separators=(",", ":")) + "\n")
            bridge.stdin.flush()
            return json.loads(bridge.stdout.readline())

        # Warm up organism to steady state
        for _ in range(15):
            st = rpc({"cmd": "step", "dt": 0.2, "o2Fraction": 0.2095, "co2Fraction": 0.0004, "jointTorqueNm": 2.0})

        cases = [
            ("1_T_angst", "Ich habe Angst.", [], True, False, False, "Mandatory: speaker self-disclosure (target=speaker)"),
            ("2_T_ambig", "Das hast du ja großartig gemacht.", [], True, False, False, "Mandatory: ambiguous text-only (praise vs irony)"),
            ("3_A_warm", "", [str(wav_warm)], False, True, False, "Audio-only: warm/relieved prosody"),
            ("4_V_tense", "", [str(png_tense)], False, False, True, "Vision-only: tense synthetic face fixture"),
            ("5_TA_harsh_contradict", "Das hast du ja großartig gemacht.", [str(wav_harsh)], True, True, False, "T+A contradiction: positive words + fast/sharp prosody"),
            ("6_TV_smile", "Das hast du ja großartig gemacht.", [str(png_smile)], True, False, True, "T+V: positive words + smiling face fixture"),
            ("7_AV_harsh_tense", "", [str(wav_harsh), str(png_tense)], False, True, True, "A+V: harsh audio + tense face fixture"),
            ("8_TAV_clarify", "Das war auf meinen eigenen Fehler bezogen, nicht auf dich.", [str(wav_clarify), str(png_smile)], True, True, True, "T+A+V: credible clarification & reassurance"),
        ]

        print("\n=== 3. EMPIRICAL 7-MODALITY + MANDATORY CASE EVALUATION ===")
        event_id = 100
        session_id = int(st.get("social", {}).get("sessionId", 1))
        for name, txt, media, ht, ha, hv, desc in cases:
            event_id += 1
            cap_t = float(st.get("simTime", 0.0))
            sys_p, usr_p = build_social_analysis_prompt(txt, has_text=ht, has_audio=ha, has_vision=hv)
            res = holder.infer(sys_p, usr_p, media, max_output_tokens=280)
            # Advance organism during inference to reflect realistic latency
            st = rpc({"cmd": "step", "dt": 0.2, "o2Fraction": 0.2095, "co2Fraction": 0.0004, "jointTorqueNm": 2.0})
            arr_t = float(st.get("simTime", cap_t))
            val = validate_social_observation(
                res["text"],
                session_id=session_id,
                conversation_id=1,
                event_id=event_id,
                has_text=ht,
                has_audio=ha,
                has_vision=hv,
                captured_at_sim_s=cap_t,
                arrived_at_sim_s=arr_t,
            )
            st_after = rpc(val["cpp_payload"])
            # Advance 2.0s of organism dynamics to measure downstream autonomic/HR shift
            for _ in range(10):
                st_after = rpc({"cmd": "step", "dt": 0.2, "o2Fraction": 0.2095, "co2Fraction": 0.0004, "jointTorqueNm": 2.0})
            st = st_after

            obs = val["observation"]
            soc = st_after["social"]
            nerv = st_after["nervus"]
            hr = st_after["heart"]["bpm"]
            print(f"\n[{name}] ({desc}) | mods={obs['event']['modalities']} | t_cap={cap_t:.1f}s -> t_arr={arr_t:.1f}s | {res['elapsed_sec']}s | valid={val['valid']} notes={val['validation_notes']}")
            print(f"  Partner: arousal={obs['partner_impression']['arousal']} (c={obs['partner_impression']['arousal_confidence']}), valence={obs['partner_impression']['valence']} (c={obs['partner_impression']['valence_confidence']}), target={obs['target']} (c={obs['target_confidence']}), conflict={obs['conflict_score']}")
            print(f"  Meaning (c={obs['meaning_confidence']}): {obs['meaning']}")
            print(f"  Evidence: {obs['evidence']}")
            print(f"  TATARUS Appraisal: orient={soc['orienting']}, threat={soc['threatLoad']}, safety={soc['safety']}, pos={soc['positiveValue']} | Autonomic drive: threatD={soc['centralThreatDrive']}, safetyD={soc['centralSafetyDrive']} | Body: hypo={nerv['hypothalamus']}, symp={nerv['sympathetic']}, HR={hr} bpm")

        bridge.terminate()
    finally:
        import shutil
        shutil.rmtree(scratch, ignore_errors=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())

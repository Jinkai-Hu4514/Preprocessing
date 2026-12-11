"""统计 ElderAL 中因帧数不足而被 Bandpass 跳过的样本。"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter


TEST_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEST_DIR.parents[1]
DATA_ROOT = REPO_ROOT / "datasets" / "elder"
OUTPUT = TEST_DIR / "results" / "elder_bandpass_bypass.json"
FILTER = {"order": 4, "low_freq": 0.5, "high_freq": 50.0, "fs": 1000.0}

sys.path.insert(
    0, str(REPO_ROOT / "SDP-Sensing-Data-Protocol-for-Scalable-Wireless-Sensing-main" / "src")
)

from wsdp.algorithms.denoising_butterworth import butterworth_bandpass
from wsdp.readers import get_reader_class


def minimum_frames() -> int:
    nyquist = FILTER["fs"] / 2
    cutoff = [FILTER["low_freq"] / nyquist, FILTER["high_freq"] / nyquist]
    b, a = butter(FILTER["order"], cutoff, btype="band")
    return 3 * max(len(a), len(b)) + 1


def measure_bypass(data_root: Path) -> dict:
    reader = get_reader_class("elderAL")()
    threshold = minimum_frames()
    valid = bypassed = unchanged = 0
    for path in sorted(data_root.rglob("*.csv")):
        if "truth" in path.name.lower() or not reader.sniff(str(path)):
            continue
        record = reader.read_file(str(path))
        frames = sorted(record.frames, key=lambda frame: frame.timestamp)
        if len(frames) < 2:
            continue
        valid += 1
        if len(frames) < threshold:
            bypassed += 1
            raw = np.stack([frame.csi_array for frame in frames])
            output = butterworth_bandpass(raw, **FILTER)
            unchanged += int(np.array_equal(raw, output, equal_nan=True))

    if not valid:
        raise RuntimeError(f"No valid ElderAL samples under {data_root}")
    if unchanged != bypassed:
        raise RuntimeError("Bandpass changed samples below its minimum frame count")
    return {
        "filter": FILTER,
        "minimum_frames": threshold,
        "valid_samples": valid,
        "bypass_samples": bypassed,
        "bypass_rate": bypassed / valid,
        "bypass_unchanged_samples": unchanged,
    }


def main() -> None:
    result = measure_bypass(DATA_ROOT)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"ElderAL 旁路 {result['bypass_samples']}/{result['valid_samples']} "
          f"({result['bypass_rate']:.2%})")
    print(OUTPUT)


if __name__ == "__main__":
    main()

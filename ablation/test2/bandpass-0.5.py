"""按修正后的 200 Hz 采样率做 50 Hz 低通，训练 XRF55 并保存测试准确率。"""

import argparse

import xrf55_bandpass_200hz as experiment
import torch


OUTPUT = experiment.TEST_DIR / "results" / "xrf55_lowpass_200hz_accuracy.csv"
LOWPASS_HZ = experiment.PIPELINE["denoise"]["high_freq"]
LOWPASS = {
    **experiment.PIPELINE,
    "denoise": {
        "method": "butterworth",
        "order": experiment.PIPELINE["denoise"]["order"],
        "cutoff": LOWPASS_HZ / (experiment.FS_HZ / 2),
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--check", action="store_true", help="只检查实验配置、样本和划分")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    protocol = experiment.load_protocol()
    print(f"XRF55 | {len(protocol[0])} 样本 | 03/04/13 | {experiment.MODELS} | seeds={experiment.SEEDS}")
    print(f"修正采样率 {experiment.FS_HZ:g} Hz | 低通截止频率 {LOWPASS_HZ:g} Hz")
    print(f"训练 {experiment.EPOCHS} epochs | device={args.device}")
    if args.check:
        return

    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available()
            or (device.index is not None and device.index >= torch.cuda.device_count())):
        parser.error(f"CUDA device unavailable: {args.device}")

    print("开始 50 Hz 低通组", flush=True)
    rows = list(experiment.run_accuracy_rows(protocol, LOWPASS, args.workers, device))
    experiment.write_accuracy(OUTPUT, rows)
    print(OUTPUT)


if __name__ == "__main__":
    main()

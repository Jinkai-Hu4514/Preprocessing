import full_test_gait

CUDA_DEVICE_INDEX = 2  # 独立于第 1–160 种组合的 GPU 编号。


if __name__ == "__main__":
    full_test_gait.CUDA_DEVICE_INDEX = CUDA_DEVICE_INDEX
    full_test_gait.main(start=315, stop=320)

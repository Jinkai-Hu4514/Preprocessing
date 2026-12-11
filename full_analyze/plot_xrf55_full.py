"""Plot XRF55 full-test accuracy for ResNet1D and THAT."""

if __package__:
    from .full_test_plot import DATASETS, plot_full_test
else:
    from full_test_plot import DATASETS, plot_full_test


def main():
    plot_full_test("xrf55", "XRF55", **DATASETS["xrf55"])


if __name__ == "__main__":
    main()

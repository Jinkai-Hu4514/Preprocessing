"""Plot Widar 3.0 full-test accuracy for MLP and ResNet1D."""

if __package__:
    from .full_test_plot import DATASETS, plot_full_test
else:
    from full_test_plot import DATASETS, plot_full_test


def main():
    plot_full_test("widar", "Widar 3.0", **DATASETS["widar"])


if __name__ == "__main__":
    main()

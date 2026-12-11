"""Plot Elder full-test accuracy for CSITime and ResNet2D."""

if __package__:
    from .full_test_plot import DATASETS, plot_full_test
else:
    from full_test_plot import DATASETS, plot_full_test


def main():
    plot_full_test("elder", "Elder", **DATASETS["elder"])


if __name__ == "__main__":
    main()

"""Plot Gait full-test accuracy for MLP and WiFlexFormer."""

if __package__:
    from .full_test_plot import DATASETS, plot_full_test
else:
    from full_test_plot import DATASETS, plot_full_test


def main():
    plot_full_test("gait", "Gait", **DATASETS["gait"])


if __name__ == "__main__":
    main()

"""Settings shared by every script."""
DATASETS = {
    # name: (file, target column, other channels, scale applied to the target for reporting)
    "Alibaba": ("machine_usage_days_1_to_8_grouped_300_seconds.csv", "cpu_util_percent",
                ["mem_util_percent", "net_in", "net_out", "disk_io_percent"], 1.0),
    "Google": ("instance_usage_grouped_300_seconds_month.csv", "avg_cpu",
               ["avg_mem", "avg_assigned_mem", "avg_cycles_per_instruction"], 100.0),
    "Azure": ("vm_cpu_readings_month_aggregated_cpu_mem.csv", "cpu_usage",
              ["assigned_mem"], None),          # None: divide by training mean, times 100
}
SPLIT = (0.60, 0.70, 0.80)      # train | validation | calibration | test
HORIZON = 12                    # 12 steps of 5 min = 60 min, predicted jointly
REPORT_H = (1, 3, 6, 12)
WINDOWS = (12, 24, 48)
UNITS = (16, 32)
SEEDS = tuple(range(10))
MAX_EPOCHS = 150
PATIENCE = 12
BATCH = 64
LR = 1e-3
DROPOUT = 0.2
L2 = 1e-4
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)

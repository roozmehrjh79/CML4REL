import numpy as np
lower = 0.3656
upper = 60.5774
num_values = 8

num_quantiles = num_values - 1
range_log = np.log10(upper) - np.log10(lower)
step_log = range_log / num_quantiles

values = []

for i in range(num_values):
    value = np.power(10, np.log10(lower) + i * step_log)
    values.append(value)
    # print(f"{value:.2f} (fF)")
    
print(values)
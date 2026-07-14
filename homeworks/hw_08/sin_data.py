import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sample_count = 5000
linespace = np.linspace(0, 1, 10000)

# random samples
indices = np.sort(np.random.choice(len(linespace), size=sample_count, replace=False))
x01 = linespace[indices]
indices = np.sort(np.random.choice(len(linespace), size=sample_count, replace=False))
x02 = linespace[indices]
Y = np.sin(2 * np.pi * x01) * np.sin(2 * np.pi * x02)

# regular samples
x11 = np.linspace(0, 1, sample_count)
Y2 = np.sin(2 * np.pi * x11) * np.sin(2 * np.pi * x11)

# random_samples = {
#     'x1': x01,
#     'x2': x02,
#     'y': Y
# }
# df = pd.DataFrame(random_samples)
# df.to_csv('homeworks/hw_08/random_samples.csv', index=False)

# regular_samples = {
#     'x1': x11,
#     'x2': x11,
#     'y': Y2
# }
# df1 = pd.DataFrame(random_samples)
# df1.to_csv('homeworks/hw_08/regular_samples.csv', index=False)

plt.plot(Y, label='Random')
plt.plot(Y2, label='Regular')
plt.title('Plot of y = sin(2*pi*x1) * sin(2*pi*x2)')
plt.legend()
plt.show()

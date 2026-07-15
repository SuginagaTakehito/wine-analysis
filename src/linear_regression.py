import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/wine.csv")

x = df["alcohol"].to_numpy()
y = df["quality"].to_numpy()

a, b = np.polyfit(x, y, 1)

print(f"傾き: {a:.2f}")
print(f"切片: {b:.2f}")

y_pred = a * x + b

idx = np.argsort(x)

plt.scatter(x, y, label="data")
plt.plot(x[idx], y_pred[idx], color="red",
         label=f"y={a:.2f}x+{b:.2f}")

plt.xlabel("alcohol")
plt.ylabel("quality")
plt.legend()
plt.show()
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import splev, splrep

kh = np.loadtxt("Shen_1981_Fig4.csv", delimiter=",", skiprows=1)
angles, ce = np.loadtxt("Shen_1981_Fig12.csv", delimiter=",", skiprows=1, unpack=True)

# Average the overlapping pairs near 27° and 59°.
kh[3] = kh[3:5].mean(axis=0)
kh[8] = kh[8:10].mean(axis=0)
angles_kh, kh_ft = np.delete(kh, [4, 9], axis=0).T


def plot_fit(name, angles, values):
    # The three Engauge axis points map graph coordinates to scan pixels.
    axes = ET.parse(name + ".dig").findall(".//Point[@IsAxisPoint='True']")
    graph, pixels = [], []
    for point in axes:
        g = point.find("PositionGraph")
        p = point.find("PositionScreen")
        graph.append([float(g.get("X")), float(g.get("Y")), 1])
        pixels.append([float(p.get("X")), float(p.get("Y"))])

    transform = np.linalg.solve(graph, pixels)
    xy = np.column_stack((angles, values, np.ones_like(angles))) @ transform
    image = Image.open(name + ".png").convert("RGB")
    ImageDraw.Draw(image).line(xy.ravel().tolist(), fill="#e22536", width=6)
    image.save(name + "_fit_representation.png")


t, c, k = splrep(angles_kh, kh_ft*0.3048, s=0)
print("Shen_1981_V_notch_weir_kh_tck =", (t.tolist(), c.tolist(), k))
x = np.linspace(angles_kh[0], angles_kh[-1], 2000)
plot_fit("Shen_1981_Fig4", x, splev(x, (t, c, k))/0.3048)  # Figure 4 uses feet.

t, c, k = splrep(angles, ce, s=0)
print("Shen_1981_V_notch_weir_Ce_tck =", (t.tolist(), c.tolist(), k))
x = np.linspace(angles[0], angles[-1], 2000)
plot_fit("Shen_1981_Fig12", x, splev(x, (t, c, k)))

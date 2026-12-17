import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.signal import butter, filtfilt
from scipy.integrate import cumulative_trapezoid

# Mittausdata
url = "https://raw.githubusercontent.com/quantumchip/soveltavan-matematiikan-ja-fysiikan-projekti/main/data/"
acc = pd.read_csv(url + "Linear%20Acceleration.csv")
gps = pd.read_csv(url + "Location.csv")

# GPS-data
t_gps = gps["Time (s)"]
velocity = gps["Velocity (m/s)"]
duration = t_gps.iloc[-1] - t_gps.iloc[0]

# Matka trapetsimenetelmällä ja keskinopeus
distance = cumulative_trapezoid(velocity, t_gps, initial=0)
total_distance = distance[-1]
mean_velocity = total_distance / duration
mean_velocity_kmh = mean_velocity * 3.6

# Kiihtyvyysdata
t_acc = acc["Time (s)"]
ax = acc["Linear Acceleration x (m/s^2)"]
ay = acc["Linear Acceleration y (m/s^2)"]
az = acc["Linear Acceleration z (m/s^2)"]

# Z komponentti ja näytteenottotaajuus
signal = az
dt = np.mean(np.diff(t_acc))
fs = 1 / dt

# Butterworth suodatus, taajuusalue 0,7–3 Hz
b, a = butter(3, [0.7, 3.0], btype="bandpass", fs=fs)
filtered_acc = filtfilt(b, a, signal)

# Askelmäärä nollakohtien ylityksistä (kaksi ylitystä per askel)
sign_changes = np.diff(np.sign(filtered_acc))
zero_crossings = np.count_nonzero(sign_changes)
steps_filtered = round(zero_crossings / 2)

# Fourier-analyysi ja tehospektritiheys
N = len(signal)
fourier = np.fft.fft(signal, N)
freq = np.fft.fftfreq(N, dt)
psd = np.real(fourier * np.conj(fourier)) / (N * fs)

# Positiiviset taajuudet
positive = freq > 0
freq_positive = freq[positive]
psd_positive = 2 * psd[positive]

# Hallitseva askeltaajuus väliltä 0,7–3 Hz
walking_range = (freq_positive >= 0.7) & (freq_positive <= 3.0)
walking_freq = freq_positive[walking_range]
walking_psd = psd_positive[walking_range]
dominant_freq = walking_freq[np.argmax(walking_psd)]

# Askelmäärä Fourier-analyysillä
duration_acc = t_acc.iloc[-1] - t_acc.iloc[0]
steps_fourier = round(dominant_freq * duration_acc)
cadence = dominant_freq * 60

# Askelpituus ja askelmäärien ero
step_length = total_distance / steps_filtered
step_difference = abs(steps_filtered - steps_fourier)
difference_percent = step_difference / steps_filtered * 100

# Streamlit-sivun asetukset
st.set_page_config(page_title="Liikeanalyysi", layout="wide")
plt.style.use("dark_background")

# Harjoituksen yhteenveto
st.title("Liikeanalyysi")
st.write("Puhelimen GPS- ja kiihtyvyysdataan perustuva kävelyanalyysi.")
st.header("Harjoituksen yhteenveto")

col1, col2, col3 = st.columns(3)
col1.metric("Kuljettu matka", f"{total_distance:.1f} m")
col2.metric("Keskinopeus", f"{mean_velocity_kmh:.2f} km/h")

minutes, seconds = divmod(round(duration), 60)
col3.metric("Mittauksen kesto", f"{minutes} min {seconds} s")

col1, col2, col3 = st.columns(3)
col1.metric("Askeleet (suodatus)", steps_filtered)
col2.metric("Askeleet (Fourier)", steps_fourier)
col3.metric("Askelpituus", f"{step_length * 100:.1f} cm")


# Reitti kartalla
st.divider()
st.header("Reitti ja nopeus")

map_data = gps[["Latitude (°)", "Longitude (°)"]].rename(columns={
    "Latitude (°)": "lat",
    "Longitude (°)": "lon"
})

st.map(map_data, size=3, color="#B73420")


# Nopeuden kuvaaja

st.subheader("Nopeuden vaihtelu")
fig, ax_plot = plt.subplots(figsize=(10, 3))
ax_plot.plot(t_gps, velocity * 3.6, color="#2CB1A1")
ax_plot.set_xlabel("Aika (s)")
ax_plot.set_ylabel("Nopeus (km/h)")
ax_plot.grid(alpha=0.3)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# Kiihtyvyyskomponenttien vertailu
st.divider()
st.header("Kiihtyvyysdatan analyysi")
mask = (t_acc >= 5) & (t_acc <= 15)

fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

axes[0].plot(t_acc[mask], ax[mask], color="steelblue")
axes[0].set_ylabel("x (m/s²)")
axes[0].set_title("X-komponentti")

axes[1].plot(t_acc[mask], ay[mask], color="seagreen")
axes[1].set_ylabel("y (m/s²)")
axes[1].set_title("Y-komponentti")

axes[2].plot(t_acc[mask], az[mask], color="darkorange")
axes[2].set_ylabel("z (m/s²)")
axes[2].set_title("Z-komponentti")
axes[2].set_xlabel("Aika (s)")

for axis in axes:
    axis.grid(alpha=0.3)

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.write("Analyysiin valittiin z-komponentti, koska siinä kävelyliike "
         "toistuu säännöllisesti ja kiihtyvyyden vaihtelu on suurinta.")

# Suodatetun kiihtyvyyden kuvaaja
st.subheader("Suodatettu kiihtyvyysdata")
start_time, end_time = st.slider(
    "Valitse tarkasteltava aikaväli (s)",
    min_value=0,
    max_value=int(t_acc.iloc[-1]),
    value=(10, 30)
)
mask = (t_acc >= start_time) & (t_acc <= end_time)

fig, ax_plot = plt.subplots(figsize=(10, 3))
ax_plot.plot(t_acc[mask], filtered_acc[mask], color="#D7BE18")
ax_plot.axhline(0, color="gray", linestyle="--")
ax_plot.set_xlabel("Aika (s)")
ax_plot.set_ylabel("Kiihtyvyys (m/s²)")
ax_plot.set_title("Suodatettu z-komponentti")
ax_plot.grid(alpha=0.3)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# Tehospektritiheyden kuvaaja
st.divider()
st.header("Taajuusanalyysi")

fig, ax_plot = plt.subplots(figsize=(10, 3))
ax_plot.plot(freq_positive, psd_positive, color="#2CB1A1")
ax_plot.axvline(dominant_freq, color="darkorange", linestyle="--",
                label=f"Hallitseva taajuus: {dominant_freq:.2f} Hz")
ax_plot.set_xlim(0, 10)
ax_plot.set_xlabel("Taajuus (Hz)")
ax_plot.set_ylabel("Tehospektritiheys ((m/s²)²/Hz)")
ax_plot.grid(alpha=0.3)
ax_plot.legend()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# Taajuusanalysin tulokset
col1, col2, col3 = st.columns(3)
col1.metric("Hallitseva askeltaajuus", f"{dominant_freq:.2f} Hz")
col2.metric("Askeltiheys", f"{cadence:.0f} askelta/min")
col3.metric("Askelmäärien ero", f"{difference_percent:.2f} %")

# Tulosten tarkastelu
st.write(f"Askelmäärien ero on {step_difference} askelta. "
         "Suodatuksessa askeleet arvioidaan nollakohtien ylityksistä "
         "ja Fourier-analyysissä hallitsevan taajuuden ja ajan perusteella.")

st.subheader("Mittauksen rajoitteet")
st.write(
    "Terveydellisistä syistä en pystynyt kasvattamaan "
    "kävelynopeutta merkittävästi tai juoksemaan mittauksen aikana. "
    "Tämän vuoksi kävelynopeus pysyi melko tasaisena, eivätkä "
    "kolme eri nopeustasoa erotu mittausdatasta."
)

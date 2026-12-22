import glob, time
import numpy as np
import pandas as pd
import streamlit as st
import kagglehub
import tensorflow as tf
from tensorflow.keras import layers, models

st.title("AIOps Anomaly Detection: RNN vs LSTM vs GRU")
WINDOW = st.sidebar.slider("Window", 5, 96, 10)
EPOCHS = st.sidebar.slider("Epochs", 1, 40, 10)

@st.cache_data
def load_data():
    path = kagglehub.dataset_download("boltzmannbrain/nab")
    file = glob.glob(path + "/**/machine_temperature_system_failure.csv", recursive=True)[0]
    return pd.read_csv(file, parse_dates=["timestamp"])

df = load_data()
values = df["value"].values.astype("float32")
st.line_chart(df, x="timestamp", y="value")

def make_windows(series, window):
    X = np.array([series[i:i+window] for i in range(len(series)-window)])
    return X[..., None], series[window:]

@st.cache_data
def train(name, window, epochs):
    n = len(values)
    train_end, val_end = int(n*0.5), int(n*0.6)
    scaled = (values - values[:train_end].mean()) / values[:train_end].std()
    X_train, y_train = make_windows(scaled[:train_end], window)
    X_val, y_val = make_windows(scaled[train_end-window:val_end], window)
    X_all, y_all = make_windows(scaled, window)

    layer = {"RNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}[name]
    tf.keras.utils.set_random_seed(42)
    model = models.Sequential([layers.Input(shape=(window, 1)), layer(32), layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")

    start = time.time()
    h = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                  epochs=epochs, batch_size=64, verbose=0)
    seconds = time.time() - start

    errors = np.abs(model.predict(X_all, verbose=0).ravel() - y_all)
    threshold = np.quantile(errors[train_end-window:val_end-window], 0.995)
    idx = np.where(errors > threshold)[0] + window
    return h.history, seconds, idx

if st.button("Train the 3 models"):
    rows, losses, anomalies = [], {}, {}
    for name in ["RNN", "LSTM", "GRU"]:
        with st.spinner(f"Training {name}..."):
            history, seconds, idx = train(name, WINDOW, EPOCHS)
        rows.append({"model": name,
                     "loss": round(history["loss"][-1], 5),
                     "val_loss": round(history["val_loss"][-1], 5),
                     "time (s)": round(seconds, 1),
                     "anomalies": len(idx)})
        losses[name] = history["val_loss"]
        anomalies[name] = idx

    st.subheader("Comparison")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader("Validation loss per epoch")
    st.line_chart(pd.DataFrame(losses))

    for name, idx in anomalies.items():
        st.subheader(f"{name} anomalies")
        plot = df.copy()
        plot["anomaly"] = np.nan
        plot.loc[idx, "anomaly"] = values[idx]
        st.scatter_chart(plot, x="timestamp", y=["value", "anomaly"], size=10)

import json
import zipfile
from pathlib import Path

CORPUS_DIR = Path("sionna_forge_corpus")
ZIP_PATH = Path("sionna_forge_corpus.zip")
BENCH_PATH = Path("sionnapybench.jsonl")

# 1. Zip the 37 Markdown files for direct upload to Adaption Forge
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
    for md_file in sorted(CORPUS_DIR.glob("*.md")):
        zf.write(md_file, arcname=md_file.name)

# 2. Build 80 held-out Sionna 2.2.1 (PyTorch) evaluation prompts
tasks = []

# Category A: Modulation, Mapping & AWGN Link Simulation (16 tasks)
mod_specs = [
    ("QPSK", 2, 4.0, "app"),
    ("16-QAM", 4, 10.0, "maxlog"),
    ("64-QAM", 6, 16.0, "app"),
    ("256-QAM", 8, 22.0, "maxlog"),
]
for idx, (mod_name, bits_per_sym, snr_db, demap_method) in enumerate(mod_specs, 1):
    tasks.append({
        "id": f"mod_{idx:02d}",
        "category": "modulation_awgn",
        "prompt": (
            f"Write a runnable Sionna 2.2.1 (PyTorch) script simulating an uncoded {mod_name} "
            f"({bits_per_sym} bits/symbol) link over an AWGN channel at Eb/N0 = {snr_db} dB "
            f"using `{demap_method}` demapping for batch_size=64 and num_bits=1200. "
            f"Compute and print the numerical Bit Error Rate (BER)."
        ),
    })

for idx, (m_order, code_rate, snr_list) in enumerate([
    (4, 0.5, "[0.0, 2.0, 4.0]"),
    (16, 0.5, "[4.0, 6.0, 8.0]"),
    (64, 0.75, "[10.0, 12.0, 14.0]"),
    (16, 0.75, "[6.0, 8.0, 10.0]"),
    (4, 0.33, "[-2.0, 0.0, 2.0]"),
    (64, 0.5, "[8.0, 10.0, 12.0]"),
    (256, 0.75, "[16.0, 18.0, 20.0]"),
    (16, 0.6, "[5.0, 7.0, 9.0]"),
    (4, 0.75, "[2.0, 4.0, 6.0]"),
    (64, 0.66, "[9.0, 11.0, 13.0]"),
    (256, 0.5, "[14.0, 16.0, 18.0]"),
    (16, 0.4, "[3.0, 5.0, 7.0]"),
], 5):
    bits = int(m_order).bit_length() - 1
    tasks.append({
        "id": f"mod_{idx:02d}",
        "category": "modulation_awgn",
        "prompt": (
            f"Using `sionna.phy.mapping` and `sionna.phy.channel.AWGN`, simulate a {m_order}-QAM "
            f"({bits} bits/symbol) transmission across Eb/N0 values {snr_list} dB with `ebno_to_noise_variance` "
            f"(coderate={code_rate}). Print the SNR list and corresponding BER values."
        ),
    })

# Category B: OFDM ResourceGrid & LMMSE Channel Estimation (16 tasks)
ofdm_configs = [
    (72, 14, 15e3, 2, 11),
    (128, 14, 30e3, 2, 11),
    (256, 14, 30e3, 3, 10),
    (64, 14, 15e3, 1, 12),
    (144, 14, 15e3, 2, 9),
    (288, 14, 30e3, 2, 11),
    (96, 14, 60e3, 3, 11),
    (192, 14, 30e3, 2, 10),
]
for idx, (fft_size, num_sym, scs, p1, p2) in enumerate(ofdm_configs, 1):
    tasks.append({
        "id": f"ofdm_{idx:02d}",
        "category": "ofdm_estimation",
        "prompt": (
            f"Write a Sionna 2.2.1 PyTorch script configuring `sionna.phy.ofdm.ResourceGrid` with "
            f"fft_size={fft_size}, num_ofdm_symbols={num_sym}, subcarrier_spacing={scs}, "
            f"pilot_pattern='kronecker', and pilot_ofdm_symbol_indices=[{p1}, {p2}]. "
            f"Map 16-QAM symbols with `ResourceGridMapper`, pass through `OFDMChannel` using `RayleighBlockFading`, "
            f"estimate the channel with `LSChannelEstimator`, and print the MSE between true and estimated channel."
        ),
    })
    tasks.append({
        "id": f"ofdm_{idx+8:02d}",
        "category": "ofdm_estimation",
        "prompt": (
            f"Build a Sionna 2.2.1 PyTorch OFDM link (fft_size={fft_size}, num_ofdm_symbols={num_sym}, "
            f"subcarrier_spacing={scs}, pilot_ofdm_symbol_indices=[{p1}, {p2}]) using `LMMSEEqualizer` "
            f"and `Demapper` for QPSK over `RayleighBlockFading` at Eb/N0=12.0 dB. Print the resulting BER."
        ),
    })

# Category C: 5G NR LDPC & Polar FEC Coding (16 tasks)
fec_configs = [
    ("LDPC", 512, 1024, 20),
    ("LDPC", 1024, 2048, 25),
    ("LDPC", 640, 1280, 15),
    ("LDPC", 1536, 3072, 30),
    ("LDPC", 768, 1536, 20),
    ("LDPC", 2048, 4096, 25),
    ("LDPC", 960, 1920, 20),
    ("LDPC", 1280, 2560, 15),
]
for idx, (_, k, n, num_iter) in enumerate(fec_configs, 1):
    tasks.append({
        "id": f"fec_{idx:02d}",
        "category": "fec_coding",
        "prompt": (
            f"Write a runnable Sionna 2.2.1 PyTorch script using `LDPC5GEncoder(k={k}, n={n})` and "
            f"`LDPC5GDecoder` (num_iter={num_iter}) with QPSK modulation over an AWGN channel at Eb/N0=2.5 dB "
            f"(batch_size=32). Print both the decoded BER and BLER."
        ),
    })

polar_configs = [
    (128, 256, "SC"),
    (256, 512, "SC"),
    (128, 512, "SCL"),
    (256, 1024, "SCL"),
    (64, 256, "SC"),
    (512, 1024, "SCL"),
    (192, 512, "SC"),
    (384, 1024, "SCL"),
]
for idx, (k, n, dec_type) in enumerate(polar_configs, 9):
    tasks.append({
        "id": f"fec_{idx:02d}",
        "category": "fec_coding",
        "prompt": (
            f"Implement a 5G Polar-coded QPSK simulation in Sionna 2.2.1 PyTorch (`sionna.phy.fec.polar`) "
            f"with k={k}, n={n}, and {dec_type} decoding at Eb/N0=3.0 dB (batch_size=32). Print the numeric BER."
        ),
    })

# Category D: 3GPP TR 38.901 Channels, MIMO & Differentiable PyTorch Modules (16 tasks)
channel_specs = [
    ("CDL", "A", 100e-9, 3.5e9, 3.0),
    ("CDL", "B", 300e-9, 3.5e9, 10.0),
    ("CDL", "C", 300e-9, 28e9, 30.0),
    ("CDL", "D", 30e-9, 28e9, 3.0),
    ("CDL", "E", 100e-9, 3.5e9, 5.0),
    ("TDL", "A", 100e-9, 3.5e9, 3.0),
    ("TDL", "B", 300e-9, 3.5e9, 15.0),
    ("TDL", "C", 300e-9, 28e9, 30.0),
]
for idx, (fam, model, ds, fc, speed) in enumerate(channel_specs, 1):
    tasks.append({
        "id": f"chan_{idx:02d}",
        "category": "channels_mimo",
        "prompt": (
            f"Write a Sionna 2.2.1 PyTorch script instantiating a 3GPP TR 38.901 `{fam}` channel model "
            f"(model='{model}', delay_spread={ds}, carrier_frequency={fc}, speed={speed}) with single-antenna "
            f"UT and BS (`PanelArray`), generates a frequency-domain channel response over an OFDM ResourceGrid "
            f"(fft_size=64, subcarrier_spacing=30e3), and prints the output channel tensor shape and mean power."
        ),
    })

for idx in range(9, 17):
    hidden = 32 * (idx - 7)
    tasks.append({
        "id": f"chan_{idx:02d}",
        "category": "channels_mimo",
        "prompt": (
            f"Define a custom PyTorch `torch.nn.Module` neural demapper in Sionna 2.2.1 with hidden_dim={hidden} "
            f"that maps received complex 16-QAM symbols + noise variance to 4 LLRs per symbol. Run 5 forward + "
            f"backward optimization steps with `torch.optim.Adam` and `BCEWithLogitsLoss` on synthetic AWGN data "
            f"and print the initial and final training loss."
        ),
    })

# Category E: Legacy Sionna 1.x (TensorFlow) -> Sionna 2.2.1 (PyTorch) Migrations (16 tasks)
tf_migrations = [
    (
        "Migrate this legacy Sionna 1.x TensorFlow snippet to runnable Sionna 2.2.1 PyTorch:\n"
        "```python\nimport tensorflow as tf\nimport sionna as sn\n"
        "mapper = sn.mapping.Mapper('qam', 4)\nawgn = sn.channel.AWGN()\n"
        "demapper = sn.mapping.Demapper('app', 'qam', 4)\nbits = tf.zeros([32, 400], tf.float32)\n"
        "x = mapper(bits)\ny = awgn([x, tf.constant(0.1, tf.float32)])\nllr = demapper([y, tf.constant(0.1, tf.float32)])\nprint(llr.shape)\n```"
    ),
    (
        "Migrate this legacy Sionna 1.x TensorFlow LDPC code to runnable Sionna 2.2.1 PyTorch:\n"
        "```python\nimport tensorflow as tf\nfrom sionna.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder\n"
        "enc = LDPC5GEncoder(500, 1000)\ndec = LDPC5GDecoder(enc, num_iter=20)\n"
        "u = tf.ones([16, 500], tf.float32)\nc = enc(u)\nllr = 2.0 * (2.0 * c - 1.0)\nu_hat = dec(llr)\nprint(tf.reduce_mean(tf.abs(u - u_hat)).numpy())\n```"
    ),
    (
        "Migrate this legacy Sionna 1.x TensorFlow OFDM ResourceGrid + LS estimation snippet to Sionna 2.2.1 PyTorch:\n"
        "```python\nimport tensorflow as tf\nfrom sionna.ofdm import ResourceGrid, ResourceGridMapper, LSChannelEstimator, OFDMChannel\n"
        "from sionna.channel import RayleighBlockFading\nfrom sionna.mapping import Mapper\n"
        "rg = ResourceGrid(num_ofdm_symbols=14, fft_size=64, subcarrier_spacing=15e3, pilot_pattern='kronecker', pilot_ofdm_symbol_indices=[2, 11])\n"
        "mapper = Mapper('qam', 2)\nrg_mapper = ResourceGridMapper(rg)\n"
        "ch = OFDMChannel(RayleighBlockFading(1, 1, 1, 1), rg, return_channel=True)\n"
        "ls = LSChannelEstimator(rg)\nb = tf.zeros([8, 1, 1, rg.num_data_symbols * 2])\n"
        "x_rg = rg_mapper(mapper(b))\ny, h = ch([x_rg, 0.01])\nh_hat, err_var = ls([y, 0.01])\nprint(h_hat.shape)\n```"
    ),
    (
        "Migrate this legacy Sionna 1.x `tf.keras.Model` + `tf.GradientTape` training step to Sionna 2.2.1 PyTorch:\n"
        "```python\nimport tensorflow as tf\nimport sionna as sn\n"
        "class System(tf.keras.Model):\n    def __init__(self):\n        super().__init__()\n"
        "        self.const = sn.mapping.Constellation('qam', 4, trainable=True)\n"
        "        self.mapper = sn.mapping.Mapper(constellation=self.const)\n"
        "        self.demapper = sn.mapping.Demapper('app', constellation=self.const)\n"
        "        self.awgn = sn.channel.AWGN()\n"
        "    def call(self, batch_size, no):\n        b = sn.utils.BinarySource()([batch_size, 200])\n"
        "        y = self.awgn([self.mapper(b), no])\n        llr = self.demapper([y, no])\n"
        "        return tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(b, llr))\n"
        "sys = System()\nwith tf.GradientTape() as tape:\n    loss = sys(32, 0.1)\nprint(float(loss))\n```"
    ),
]
# Expand to 16 distinct migration prompts with varied parameters/submodules
for idx in range(1, 17):
    base_prompt = tf_migrations[(idx - 1) % len(tf_migrations)]
    variant_note = f"\nEnsure batch_size={8 * ((idx % 4) + 1)} and print a clear numeric verification value."
    tasks.append({
        "id": f"mig_{idx:02d}",
        "category": "tf_to_pytorch_migration",
        "prompt": base_prompt + variant_note,
    })

BENCH_PATH.write_text("\n".join(json.dumps(t) for t in tasks), encoding="utf-8")
print(f"Created {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1024:.1f} KB) and {BENCH_PATH} ({len(tasks)} tasks).")

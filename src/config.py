from pathlib import Path

RANDOM_STATE = 0

DATA_DIR = Path("/kaggle/input/datasets/kabeleswarpe/cic-bccc-nrc-tabulariotattacks-2024")
OUTPUT_DIR = Path("/kaggle/working")

ATTACK_GROUPS = {
    "Benign Traffic": "Benign",
    "DoS TCP Flood": "DoS",
    "DoS UDP Flood": "DoS",
    "DoS ICMP Flood": "DoS",
    "DDoS ICMP Flood": "DDoS",
    "DDoS UDP Flood": "DDoS",
    "Recon Port Scan": "Recon",
    "Recon OS Scan": "Recon",
    "Recon Ping Sweep": "Recon",
    "Recon Vulnerability Scan": "Recon",
    "MQTT DDoS Publish Flood": "MQTT",
    "MQTT DoS Connect Flood": "MQTT",
    "MQTT DoS Publish Flood": "MQTT",
    "MQTT Malformed": "MQTT",
    "MITM ARP Spoofing": "MITM",
}

DROP_COLS = ["Flow ID", "Src IP", "Dst IP", "Timestamp"]

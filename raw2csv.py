import csv

INPUT_FILE = "/home/icclab/data-csi/raw_csi.log"
OUTPUT_FILE = "/home/icclab/data-csi/csi.csv"

writer = csv.writer(
    open(
        OUTPUT_FILE,
        "w",
        newline=""
    )
)

writer.writerow([
    "type",
    "id",
    "mac",
    "rssi",
    "rate",
    "sig_mode",
    "mcs",
    "bandwidth",
    "smoothing",
    "not_sounding",
    "aggregation",
    "stbc",
    "fec_coding",
    "sgi",
    "noise_floor",
    "ampdu_cnt",
    "channel",
    "secondary_channel",
    "local_timestamp",
    "ant",
    "sig_len",
    "rx_state",
    "len",
    "first_word",
    "data"
])

with open(INPUT_FILE) as f:

    for line in f:

        line = line.strip()

        if not line.startswith("CSI_DATA"):
            continue

        try:

            quote_parts = line.split('"')

            if len(quote_parts) < 2:
                continue

            meta = quote_parts[0].rstrip(",")

            csi = quote_parts[1]

            fields = meta.split(",")

            if len(fields) != 24:
                continue

            fields.append(csi)

            writer.writerow(fields)

        except:
            pass

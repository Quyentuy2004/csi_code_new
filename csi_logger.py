#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import serial

SERIAL_PORT = "/dev/ttyACM0"
BAUDRATE = 115200

# Nhãn dữ liệu
CLASS_LABEL = ""

OUTPUT_CSV = "/home/icclab/data-csi/test1.csv"

csv_file = open(
    OUTPUT_CSV,
    "w",
    newline=""
)

writer = csv.writer(csv_file)

# Header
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
    "data",
    "class"
])

print("Opening serial:", SERIAL_PORT)

ser = serial.Serial(
    SERIAL_PORT,
    BAUDRATE,
    timeout=1
)

saved_count = 0

try:
    while True:

        line = ser.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        if not line:
            continue

        # Chỉ lấy CSI
        if not line.startswith("CSI_DATA"):
            continue

        try:

            # Tìm phần dữ liệu CSI trong dấu "
            quote_parts = line.split('"')

            if len(quote_parts) >= 2:

                meta = quote_parts[0].rstrip(",")
                csi_data = quote_parts[1]

            else:
                print("Skip invalid line")
                continue

            fields = meta.split(",")

            # Kiểm tra đủ cột metadata
            if len(fields) != 24:
                print(
                    f"Skip malformed row ({len(fields)} fields)"
                )
                continue

            # data
            fields.append(csi_data)

            # class
            fields.append(CLASS_LABEL)

            writer.writerow(fields)
            csv_file.flush()

            saved_count += 1

            if saved_count % 100 == 0:
                print(
                    f"Saved {saved_count} CSI packets"
                )

        except Exception as e:
            print("Parse error:", e)

except KeyboardInterrupt:
    print("\nStopping...")

finally:

    csv_file.close()
    ser.close()

    print("\nDone")
    print("CSV:", OUTPUT_CSV)
    print("Packets:", saved_count)

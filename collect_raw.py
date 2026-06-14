import serial

PORT = "/dev/ttyACM0"
BAUD = 921600

ser = serial.Serial(PORT, BAUD)

outfile = open(
    "/home/icclab/data-csi/raw_csi.log",
    "a"
)

count = 0

try:

    while True:

        line = ser.readline()

        if not line:
            continue

        outfile.write(
            line.decode(
                "utf-8",
                errors="ignore"
            )
        )

        count += 1

        if count % 1000 == 0:

            outfile.flush()

            print(
                f"Saved {count} packets"
            )

except KeyboardInterrupt:

    pass

finally:

    outfile.close()
    ser.close()

# Jetson deployment guide

Two parts:
1. Three ways to put the exported bundle on the Jetson (steps for each).
2. Recommended plan for the ESP32 -> Jetson -> relay system.

Commands marked **[PC]** run in PowerShell on your Windows computer. Commands marked **[Jetson]** run in a terminal on the Jetson (a screen and keyboard, or an SSH session).

Status of the software, so nothing here is a surprise:
- Working and tested here: training, the quality gate, the bundle export, `inference.py --shadow` on demo windows and on a raw CSV recording.
- Not built yet: a continuous `--live` mode. The `--serial` option exists, but it reads a fixed batch of samples and then scores them, and it has never been run on hardware.
- Never tested on a real Jetson, ESP32, relay or GPIO. Every hardware step below must be checked on the bench, in shadow mode, before you rely on it.

---

# Part 1. Three ways to put the bundle on the Jetson

You start with `jetson_bundle_<motor>.zip`, downloaded from the app's Jetson export page.

## Option A. Over the network with scp (Wi-Fi or Ethernet)

Use this when the PC and the Jetson are on the same network.

1. Connect the Jetson to the same Wi-Fi, or plug an Ethernet cable into the same router.
2. **[Jetson]** Find its address. Open a terminal and run:
   ```bash
   hostname -I
   whoami
   ```
   Note the IP (for example `192.168.1.50`) and the username.
3. **[PC]** Check the Jetson answers:
   ```powershell
   ping 192.168.1.50
   ```
4. **[PC]** Copy the zip (change the path, user and IP):
   ```powershell
   scp "C:\Users\you\Downloads\jetson_bundle_my-motor.zip" username@192.168.1.50:~/
   ```
   Type `yes` the first time, then the Jetson password. The file lands in the Jetson home folder.
5. **[Jetson]** Check it arrived: `ls ~/*.zip`
6. Continue with "After the file is on the Jetson" below.

If `scp` is not found, install the Windows "OpenSSH Client" feature (Settings, Apps, Optional features).

## Option B. Direct USB-C cable (no router needed)

Use this when you have no network. The Jetson Orin Nano developer kit normally shows up as a network device on its USB-C port with the fixed address `192.168.55.1`.

1. Use a USB cable that carries data, not a charge-only cable. Connect the Jetson's USB-C port to a USB port on the PC.
2. Power on the Jetson and wait about a minute.
3. **[PC]** Test the connection:
   ```powershell
   ping 192.168.55.1
   ```
   If there is no reply, open Windows Network Connections and look for a new adapter (it may be named "Remote NDIS" or "Ethernet"). If none appears, use Option A or C.
4. **[PC]** Copy the file (use the username you created when you first set up the Jetson):
   ```powershell
   scp "C:\Users\you\Downloads\jetson_bundle_my-motor.zip" username@192.168.55.1:~/
   ```
5. You can also work on the Jetson from the PC: `ssh username@192.168.55.1`
6. Continue with "After the file is on the Jetson" below.

You need the username and password, but not the IP address, for this option. I have not tested this on your board.

## Option C. USB stick or SD card (no network at all)

Use this when nothing else works. It needs a screen and keyboard on the Jetson.

1. **[PC]** Copy `jetson_bundle_my-motor.zip` to a USB stick formatted FAT32 or exFAT. Eject it safely in Windows.
2. Connect a monitor, keyboard and mouse to the Jetson and log in.
3. Plug in the stick. It appears in the file manager and is mounted under `/media/<username>/<stick name>`.
4. **[Jetson]** Copy the file and look at it:
   ```bash
   ls /media/$USER/
   cp /media/$USER/*/jetson_bundle_my-motor.zip ~/
   ls ~/*.zip
   ```
5. Eject the stick safely before pulling it out:
   ```bash
   sudo umount /media/$USER/*
   ```
6. Continue with "After the file is on the Jetson" below.

## After the file is on the Jetson (all three options)

**[Jetson]**
```bash
cd ~
sudo apt install -y unzip python3-venv python3-pip
unzip jetson_bundle_my-motor.zip
cd jetson_bundle_my-motor
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python inference.py --shadow
```

- Every later session: `cd ~/jetson_bundle_my-motor`, then `source .venv/bin/activate`.
- Expected output: lines such as `w0012 score 0.21 normal continue`, then `WOULD WARN`, then `WOULD STOP`, and the message `Shadow mode: relay was not touched.`
- **Python version problem.** `requirements.txt` pins the versions used to train (Python 3.13). JetPack 6 ships Python 3.10, and the pinned versions may not install. If `pip install -r requirements.txt` fails:
  1. Run `python -m pip install numpy pandas scikit-learn joblib`.
  2. If `inference.py` then fails to load the `.joblib` models, the scikit-learn versions do not match. Retrain on the Jetson: copy the whole project folder over (same three options), then run `python src/train_uploaded.py your_data.zip --name "My motor"`.
- Test your own recording: `python inference.py --shadow --raw my_recording.csv`. It must have the same column names and the same sampling rate as the training files.

---

# Part 2. Recommended plan: ESP32 -> Jetson -> relay

## The idea

```
sensors --> ESP32 --USB serial--> Jetson (model decides) --> stop command --> relay --> motor power
              |                                                      ^
              +--- hard limits (amps, stall) cut the relay itself ---+
```

- The ESP32 does what microcontrollers do well: read sensors at an exact, fixed rate.
- The Jetson does the thinking: windows, features, anomaly score, warning and stop decisions.
- The relay is driven from the ESP32, so one device owns the output. The ESP32 also applies the simple hard limits by itself, so a crashed Jetson cannot leave a stalled or overheating motor running.

Why USB serial and not Wi-Fi: a cable gives steady timing and no dropped packets. Missing or late samples change the features and would make the model score noise.

## Step 1. Fix the sampling plan before anything else

1. Find your motor's shaft frequency: rpm / 60. A motor at 3,000 rpm is 50 Hz.
2. Sampling rate for vibration = at least 10 x shaft frequency, and at least 500 Hz. Use 1,000 Hz when you can. A 50 Hz motor needs 500 Hz or more; a 200 Hz motor needs 2,000 Hz.
3. Current, rpm and temperature change slowly, but the simplest design sends them in the same row at the same rate. Repeat the last rpm and temperature value on each row.
4. Choose one rate and never change it between training and live use.

## Step 2. Wire the sensors to the ESP32

| Sensor | Connection | Notes |
|---|---|---|
| Accelerometer (MPU6050 or ADXL345) | I2C (SDA, SCL) or SPI | Set its output rate to 1,000 Hz. Mount it rigidly on the motor body and always in the same place and orientation. |
| Current (ACS712 or INA219) | ADC input, or I2C for the INA219 | ACS712 modules output up to 5 V, but the ESP32 ADC accepts 3.3 V: use a voltage divider. Use ADC1 pins, not ADC2. |
| Speed (Hall sensor, or optical) | Digital input with an interrupt | Count pulses over about 100 ms to compute rpm. |
| Temperature (DS18B20 or NTC) | 1-Wire or ADC | Read about once per second. |
| Relay module | Digital output | Use an opto-isolated module. A DC motor needs a flyback diode across it. |

Power rules: motor power on its own supply, common ground with the ESP32 and Jetson, and a hardware emergency stop and a manual reset that work without any code.

## Step 3. ESP32 firmware outline (untested starting point)

Send one text line per sample at a fixed rate:

```
time_ms,x,y,z,amps,rpm,temp
```

Use the first line as a header so the training files and live stream have the same column names. At 1,000 samples per second with about 45 characters per line you need roughly 450 kbit/s, so set the serial speed to 921600 baud or higher.

```cpp
// ESP32 sketch outline. Untested: adapt pins and sensor library to your parts.
const uint32_t PERIOD_US = 1000;      // 1,000 Hz
uint32_t next_us;
volatile uint32_t pulses = 0;
float rpm = 0, tempC = 0;
const float AMPS_LIMIT = 5.0;         // set from the motor nameplate
bool relayCut = false;

void IRAM_ATTR onPulse() { pulses++; }

void setup() {
  Serial.begin(921600);
  // init accelerometer, ADC, temperature sensor, relay pin, Hall interrupt here
  Serial.println("time_ms,x,y,z,amps,rpm,temp");
  next_us = micros();
}

void loop() {
  uint32_t now = micros();
  if ((int32_t)(now - next_us) >= 0) {
    next_us += PERIOD_US;
    float x, y, z, amps;                 // read sensors here
    // update rpm from pulses every 100 ms, temperature once per second
    if (amps > AMPS_LIMIT) relayCut = true;       // Layer 1 hard limit, no AI
    if (relayCut) { /* switch relay off here */ }
    Serial.printf("%lu,%.3f,%.3f,%.3f,%.3f,%.0f,%.1f\n", millis(), x, y, z, amps, rpm, tempC);
  }
  if (Serial.available() && Serial.read() == 'S') relayCut = true;  // stop command from the Jetson
}
```

Also add a heartbeat: if the Jetson sends nothing for a few seconds, the ESP32 goes to a safe state you choose (for example stop the motor). Decide that state deliberately for your motor.

## Step 4. Record your own training data with the same ESP32

Training data and live data must come from the same firmware, rate and sensor positions. Otherwise features will not match.

1. On the PC, log the serial stream to a CSV file (Arduino Serial Monitor, PuTTY, or a small Python script using `pyserial`).
2. Record 60 s per run: at least 5 normal runs, plus 3 or more runs of each fault you can make safely (an added weight for imbalance, a loose mount, brushing friction).
3. Keep voltage, load and sensor position the same, and note them.
4. Name the files so the label is in the name: `normal_01.csv`, `normal_02.csv`, `imbalance_01.csv`, `friction_01.csv`. Put them in one ZIP.

## Step 5. Train and export

1. Open the app, **Upload and train**, upload the ZIP, check the detected labels, rate and channels, then train.
2. Fix a wrong label in the table if needed, pick the **prototype** profile (lenient) or **production** (strict), and train.
3. Read the checks and the fixes, then open **Jetson export**, choose whether to arm the relay and download the bundle.

## Step 6. Deploy to the Jetson

Use one of the three options in Part 1.

## Step 7. Connect the ESP32 to the Jetson

1. Plug the ESP32 into a USB port on the Jetson.
2. **[Jetson]** Find the port: `ls /dev/ttyUSB* /dev/ttyACM*` (often `/dev/ttyUSB0`).
3. Allow your user to use it, then log out and in again: `sudo usermod -aG dialout $USER`
4. Check data is flowing: `python3 -m serial.tools.miniterm /dev/ttyUSB0 921600` (install with `python -m pip install pyserial`). You should see rows scrolling. Press `Ctrl+]` to quit.
5. Count the rate: rows per second must equal the rate used in training. If not, fix the ESP32 timing first.

## Step 8. Shadow mode with live data

The bundle has a live mode (`--live`). It keeps a rolling buffer of the newest samples, scores a window every stride, checks the real sample rate, and logs to `logs/alerts.csv`.

```bash
source .venv/bin/activate
python inference.py --shadow --live /dev/ttyUSB0
```

What the ESP32 must send: an optional first line with the column names used in training (matched by name, so the order may differ), then one line of numbers per sample at the training rate. Lines starting with `#` are ignored. For a bench test without hardware: `python inference.py --shadow --live fake --speed 0 --limit 50` (plumbing only, the scores mean nothing), or follow a CSV file: `--live readings.csv --speed 0`.

What the live loop does for you:
- warns if the measured rate is more than 15% away from the training rate (scores are then not trustworthy);
- applies the amps hard limit on every single sample;
- treats 5 seconds without data as a sensor failure (shadow: logs `WOULD STOP`, relay mode: cuts).

Status of testing: the loop was tested with a replayed CSV stream and with a simulated ESP32 over a pseudo-serial loopback (stop command, heartbeat, latch). It was not tested with a real ESP32, real sensors or a real relay. Stay in shadow mode until you have.

## Step 9. Leave shadow mode by criteria

Move on only when all of these hold:
- Tens of hours of normal running across the usual speeds and loads.
- False alarms below about 5 to 10% of windows.
- Faults you create on purpose are caught.
- No sensor dropouts or serial gaps.
- A person has approved, and the manual override and reset have been tested.

Repeat shadow mode for a new motor, a moved sensor, a changed rate, voltage or threshold, or a retrained model.

## Step 10. Relay mode

1. When you export, tick **Arm the relay in this bundle** on the Jetson export page, choose the stop path (ESP32, or a Jetson GPIO pin) and tick the "I understand" box. The relay is armed only if the quality gate allows it (prototype profile: not red; production profile: green). `shutdown_rules.txt` in the bundle lists exactly when the motor is cut.
2. Test the relay and its logic with a lamp before the motor. Some modules cut on HIGH, some on LOW; set `active_low` in `relay_config.json` (or tick the box at export) to match.
3. Run `python inference.py --relay --live /dev/ttyUSB0`. The Jetson sends `H` to the ESP32 every second and `S` when it decides to stop. The ESP32 sketch in `esp32/` also cuts the motor when the heartbeat stops. The sketch is a template and untested on hardware.
4. The motor is cut when a hard limit is crossed (amps, temperature, stall), when the anomaly score stays at or above 0.9 for 3 windows in a row, or when sensor data stops for 5 seconds.
5. After any cut, the relay stays off until a person resets it (`python inference.py --reset-latch`, plus the manual reset on the hardware).
6. Keep the physical emergency stop wired independently of both the ESP32 and the Jetson.

## Summary of the recommended order

1. Fix the sampling rate. 2. Wire and bench-test the ESP32. 3. Record training data with that exact firmware. 4. Train and read the checks. 5. Export the bundle. 6. Put it on the Jetson. 7. Connect the ESP32 by USB. 8. Run shadow mode. 9. Meet the exit criteria. 10. Arm the relay, with the lamp test first.

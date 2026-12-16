# Intelligent Headlight Control System

A low-cost segmented-LED adaptive headlight prototype. A laptop runs an OpenCV vision program on camera frames, maps a detected bright light to 8 horizontal columns, and sends an 8-character mask over USB serial to an ESP32. The ESP32 dims the matching columns on four WS2812B strips (left headlight, right headlight, roof light and taillight).

Project report: `Intelligent_Headlight_Control_Report_FINAL.docx` (BTECH CPT 301, Atlas SkillTech University).

## Team X, Project 10

- Leric Raju (2409308), project lead, vision pipeline
- Mohammed Yusuf (2410309), ESP32 firmware and hardware integration
- Tabish Matwankar (2410672), dashboard, assembly and documentation

Project Guide: Prof. Dr. Rabinder Henry, Professor
ATLAS uGDX School of Emerging Technology, Atlas SkillTech University, Mumbai

## Repository files

| File | Purpose |
| --- | --- |
| `car_tracker.py` | Laptop vision tracker: captures camera frames, detects and tracks a bright light source, maps it to an 8-column mask, serves the dashboard on port 8000 and sends commands to the ESP32 over USB serial at 115200 baud. |
| `Matrix_headlight_dashboard.html` | Laptop dashboard: camera view, road view, headlight view and controls. |
| `toy_car.png` | Template image for the optional SIFT toy-car mode. |
| `figures/` | Diagrams used in the report (Gantt chart, architecture, perception flow, control flow, wiring). |
| `Intelligent_Headlight_Control_Report_FINAL.docx` | Final project report. |

The ESP32 firmware sketch (`headlight_strip_firmware.ino`) is described in the report (Chapter 4 and Appendix A).

## Hardware

- ESP32 Dev Module
- 4 x WS2812B 8-LED strips: left headlight (GPIO 5), right headlight (GPIO 19), roof light (GPIO 23), taillight (GPIO 27)
- SG90 servo on GPIO 18 for roof-bar leveling
- BH1750 light sensor (GPIO 32/33), MPU-6500/9250 IMU (GPIO 25/26), SSD1306 OLED (GPIO 21/22)
- Phone camera on the laptop through the DroidCam app (or laptop webcam)
- RC car body, 3.7 V battery

## Run the tracker

```
pip install opencv-python numpy pyserial
python car_tracker.py
```

Open http://localhost:8000 for the dashboard. Options:

- `--no-serial`: do not open the serial port; use it when the browser connects to the board directly.
- One serial owner at a time: close the Arduino Serial Monitor before you run the tracker.

## Vision and control in brief

- Resize the frame to 640 px wide, convert to grayscale, blur with a 9x9 Gaussian kernel.
- Threshold at 230 out of 255, dilate twice, keep contours with area 25 to 4000 px.
- Ignore fixed room lights learned in a 2-second calibration.
- Map the horizontal extent of the light box to columns 0 to 7 and dim those columns on both headlights. No margin column.
- Hold the last box for 8 frames after the light is lost.
- The ESP32 fades each column in about 70 ms. If no mask line arrives for 1 s while the board has power, all columns return to full brightness.

Note: the ESP32 is powered through the same USB cable as the serial link. When the cable is unplugged, the board loses power and all lights go off.

## Report

The report uses only the facts and test results of this build. It has five figures, test cases TC1 to TC9, and the bill of materials (total cost Rs. 3,035). Open the DOCX in Word and update the table of contents and lists before you export to PDF.

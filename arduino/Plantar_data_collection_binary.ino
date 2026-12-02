// =========================================================================
// 16x16 Pressure Matrix Scanner - FAST BINARY version
// Board: Arduino Uno / Nano (ATmega328P)
//
// Same wiring and same scan as Plantar_data_collection.ino (including the
// dummy-read ghosting fix and its settling delays). What changed:
//   1. 1 000 000 baud instead of 115 200
//   2. binary packets instead of text (530 bytes per frame, always the same size)
//   3. faster analogRead (ADC clock 500 kHz instead of 125 kHz)
//   4. multiplexer channels set in one step (direct port writes)
//   5. no delay(5) at the end of the loop
//   6. every frame carries a frame number and the Arduino's own time (micros)
// About 7 frames/s before -> about 35 frames/s expected.
//
// Packet (all numbers little-endian):
//   0xA5 0x5A                      sync bytes
//   rows, cols                     1 byte each (16, 16)
//   frame number                   uint32, counts up by 1 per frame
//   scan start, scan end           uint32 each, micros()
//   rows*cols values               uint16 each, row by row (row 0: col 0..15, row 1: ...)
//   checksum                       uint16 = sum of all bytes from `rows` to the last value
//
// The Plantar Analysis app (v38.11 or newer) reads this format by itself.
// To see readable numbers in the Serial Monitor instead, set TEXT_OUTPUT to 1
// below (that is the old format at 115 200 baud, which the app also still reads).
// =========================================================================

#define TEXT_OUTPUT 0     // 0 = fast binary (normal use), 1 = old text format for checking by eye
#define FAST_ADC    1     // 1 = 500 kHz ADC clock (fast), 0 = Arduino default 125 kHz

// MUX 1 Pin Mapping (Vertical Strips / Drive)
const int MUX1_S0 = 2;
const int MUX1_S1 = 3;
const int MUX1_S2 = 4;
const int MUX1_S3 = 5;

// MUX 2 Pin Mapping (Horizontal Strips / Read)
const int MUX2_S0 = 6;
const int MUX2_S1 = 7;
const int MUX2_S2 = 8;
const int MUX2_S3 = 9;

// Analog Input Pin
const int ANALOG_PIN = A0;

const int MATRIX_SIZE = 16;
uint16_t sensorMatrix[MATRIX_SIZE][MATRIX_SIZE];
uint32_t frameNumber = 0;

// ---------------------------------------------------------------- multiplexers
// On the Uno / Nano, pins 2-7 are PORTD bits 2-7 and pins 8-9 are PORTB bits 0-1,
// so a channel (0-15) is set with one or two register writes instead of four
// digitalWrite() calls (~16 us each time). Other boards fall back to digitalWrite().
void setMux1Channel(uint8_t channel) {
#if defined(__AVR_ATmega328P__)
  uint8_t sreg = SREG;
  cli();
  PORTD = (PORTD & 0b11000011) | ((channel & 0x0F) << 2);           // pins 2,3,4,5 (pins 0,1 = USB serial untouched)
  SREG = sreg;
#else
  digitalWrite(MUX1_S0, bitRead(channel, 0));
  digitalWrite(MUX1_S1, bitRead(channel, 1));
  digitalWrite(MUX1_S2, bitRead(channel, 2));
  digitalWrite(MUX1_S3, bitRead(channel, 3));
#endif
}

void setMux2Channel(uint8_t channel) {
#if defined(__AVR_ATmega328P__)
  uint8_t sreg = SREG;
  cli();
  PORTD = (PORTD & 0b00111111) | ((channel & 0x03) << 6);           // pins 6,7
  PORTB = (PORTB & 0b11111100) | ((channel >> 2) & 0x03);           // pins 8,9
  SREG = sreg;
#else
  digitalWrite(MUX2_S0, bitRead(channel, 0));
  digitalWrite(MUX2_S1, bitRead(channel, 1));
  digitalWrite(MUX2_S2, bitRead(channel, 2));
  digitalWrite(MUX2_S3, bitRead(channel, 3));
#endif
}

// ---------------------------------------------------------------- sending
uint16_t checksum = 0;

void sendByte(uint8_t b) {
  Serial.write(b);
  checksum += b;
}

void sendU16(uint16_t v) {
  sendByte(v & 0xFF);
  sendByte(v >> 8);
}

void sendU32(uint32_t v) {
  sendByte(v & 0xFF);
  sendByte((v >> 8) & 0xFF);
  sendByte((v >> 16) & 0xFF);
  sendByte(v >> 24);
}

void setup() {
#if TEXT_OUTPUT
  Serial.begin(115200);
#else
  Serial.begin(1000000);
#endif

#if FAST_ADC && defined(__AVR_ATmega328P__)
  // ADC clock = 16 MHz / 32 = 500 kHz: one analogRead ~28 us instead of ~112 us.
  ADCSRA = (ADCSRA & 0b11111000) | 0b101;
#endif

  // Set MUX 1 Select Pins as Outputs
  pinMode(MUX1_S0, OUTPUT);
  pinMode(MUX1_S1, OUTPUT);
  pinMode(MUX1_S2, OUTPUT);
  pinMode(MUX1_S3, OUTPUT);

  // Set MUX 2 Select Pins as Outputs
  pinMode(MUX2_S0, OUTPUT);
  pinMode(MUX2_S1, OUTPUT);
  pinMode(MUX2_S2, OUTPUT);
  pinMode(MUX2_S3, OUTPUT);
}

void loop() {
  uint32_t scanStart = micros();

  // Scan all 16 Columns and 16 Rows (same order and delays as before)
  for (uint8_t col = 0; col < MATRIX_SIZE; col++) {
    // Select Vertical Drive Column
    setMux1Channel(col);
    delayMicroseconds(10); // Allow multiplexer switching time

    for (uint8_t row = 0; row < MATRIX_SIZE; row++) {
      // Select Horizontal Read Row
      setMux2Channel(row);
      delayMicroseconds(10);

      // --- CROSSTALK / GHOSTING FIX ---
      // Perform a dummy read to discharge the internal ADC capacitor
      analogRead(ANALOG_PIN);
      delayMicroseconds(15);

      // Actual voltage reading across 10k ohm resistor
      sensorMatrix[row][col] = analogRead(ANALOG_PIN);
    }
  }

  uint32_t scanEnd = micros();

#if TEXT_OUTPUT
  // --- old text format (for the Serial Monitor) ---
  (void)scanStart;
  (void)scanEnd;
  Serial.println("START");
  for (int r = 0; r < MATRIX_SIZE; r++) {
    for (int c = 0; c < MATRIX_SIZE; c++) {
      Serial.print(sensorMatrix[r][c]);
      if (c < MATRIX_SIZE - 1) Serial.print(",");
    }
    Serial.println();
  }
  Serial.println("END");
#else
  // --- binary packet ---
  Serial.write(0xA5);
  Serial.write(0x5A);
  checksum = 0;
  sendByte(MATRIX_SIZE);
  sendByte(MATRIX_SIZE);
  sendU32(frameNumber);
  sendU32(scanStart);
  sendU32(scanEnd);
  for (uint8_t r = 0; r < MATRIX_SIZE; r++) {
    for (uint8_t c = 0; c < MATRIX_SIZE; c++) {
      sendU16(sensorMatrix[r][c]);
    }
  }
  uint16_t sum = checksum;
  Serial.write(sum & 0xFF);
  Serial.write(sum >> 8);
#endif

  frameNumber++;
}

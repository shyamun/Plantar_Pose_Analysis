// =========================================================================
// 16x16 Pressure Matrix Scanner Code
// Board: Arduino Uno / Nano
// =========================================================================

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
int sensorMatrix[MATRIX_SIZE][MATRIX_SIZE];

// Helper function to set multiplexer channel (0 to 15)
void setMux1Channel(int channel) {
  digitalWrite(MUX1_S0, bitRead(channel, 0));
  digitalWrite(MUX1_S1, bitRead(channel, 1));
  digitalWrite(MUX1_S2, bitRead(channel, 2));
  digitalWrite(MUX1_S3, bitRead(channel, 3));
}

void setMux2Channel(int channel) {
  digitalWrite(MUX2_S0, bitRead(channel, 0));
  digitalWrite(MUX2_S1, bitRead(channel, 1));
  digitalWrite(MUX2_S2, bitRead(channel, 2));
  digitalWrite(MUX2_S3, bitRead(channel, 3));
}

void setup() {
  // Start high-speed serial communications
  Serial.begin(115200);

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
  // Scan all 16 Columns and 16 Rows
  for (int col = 0; col < MATRIX_SIZE; col++) {
    // Select Vertical Drive Column
    setMux1Channel(col);
    delayMicroseconds(10); // Allow multiplexer switching time

    for (int row = 0; row < MATRIX_SIZE; row++) {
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

  // --- TRANSMIT DATA OVER SERIAL ---
  Serial.println("START");
  for (int r = 0; r < MATRIX_SIZE; r++) {
    for (int c = 0; c < MATRIX_SIZE; c++) {
      Serial.print(sensorMatrix[r][c]);
      if (c < MATRIX_SIZE - 1) Serial.print(",");
    }
    Serial.println();
  }
  Serial.println("END");

  // Stabilize frame rate (~30 FPS)
  delay(5);
}
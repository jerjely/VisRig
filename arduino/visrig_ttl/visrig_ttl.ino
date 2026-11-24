// VisRig rig Arduino: TTL to the Neuropixels OneBox, IR LED switch, photodiode power.
//
// Serial 115200 baud, one byte per command:
//   G  TTL high         H  TTL low        (same as the old PsychoPy experiments)
//   I  IR LED on        O  IR LED off
//   ?  answers "VISRIG 1"
//
// The photodiode is powered from the Arduino (5V pin, or PD_POWER_PIN below if it hangs on a
// digital pin); its signal and ground go to the OneBox ADC, not to the Arduino.
//
// >>> Set the pin numbers to the ones your rig is wired to before uploading. <<<

const int TTL_PIN      = 8;    // TTL out -> OneBox
const int IR_LED_PIN   = 9;    // IR LED driver (transistor/MOSFET gate)
const int PD_POWER_PIN = -1;   // photodiode supply on a digital pin (-1 = powered from 5V)
const bool IR_ON_AT_START = false;

void setup() {
  pinMode(TTL_PIN, OUTPUT);
  digitalWrite(TTL_PIN, LOW);
  pinMode(IR_LED_PIN, OUTPUT);
  digitalWrite(IR_LED_PIN, IR_ON_AT_START ? HIGH : LOW);
  if (PD_POWER_PIN >= 0) {
    pinMode(PD_POWER_PIN, OUTPUT);
    digitalWrite(PD_POWER_PIN, HIGH);
  }
  Serial.begin(115200);
}

void loop() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    switch (c) {
      case 'G': digitalWrite(TTL_PIN, HIGH); break;
      case 'H': digitalWrite(TTL_PIN, LOW); break;
      case 'I': digitalWrite(IR_LED_PIN, HIGH); break;
      case 'O': digitalWrite(IR_LED_PIN, LOW); break;
      case '?': Serial.println("VISRIG 1"); break;
      default: break;
    }
  }
}

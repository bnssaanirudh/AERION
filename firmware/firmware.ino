#include "inference.h"
void setup() {
    Serial.begin(115200);
    Serial.printf("AERION self-test class %d (expected 4)\n", aerion::classify(sample_code));
}
void loop() {
    static float features[258];
    if (!Serial.available()) return;
    if (Serial.readBytes((char*)features, sizeof(features)) != sizeof(features)) {
        Serial.println("incomplete frame");
        return;
    }
    int8_t q[8];
    aerion::encode(features,q);
    Serial.println(aerion::classify(q));
}

#include <SPI.h>
#include <LoRa.h>
#include <DHT.h>
#include <WiFi.h>
#include <HTTPClient.h>

// ============================================================
//                  WIFI CONFIGURATION
// ============================================================

const char* WIFI_SSID     = "Thejas Embedded Solutions";
const char* WIFI_PASSWORD = "thejastj@123";

// ------------------------------------------------------------
// LAN IP of the PC running Flask
// ------------------------------------------------------------
const char* SERVER_HOST = "192.168.137.1";
const int   SERVER_PORT = 5000;

const char* PING_URL   = "http://192.168.137.1:5000/api/ping";
const char* SERVER_URL = "http://192.168.137.1:5000/api/esp32";


// ============================================================
//                  LORA SPI PINS (ESP32 VSPI)
// ============================================================

const int LORA_SCK  = 18;
const int LORA_MISO = 19;
const int LORA_MOSI = 23;
const int LORA_CS   = 5;
const int LORA_RST  = 14;
const int LORA_DIO0 = 26;


// ============================================================
//                  LOCAL SENSOR PINS
// ============================================================

#define DHTPIN   4
#define DHTTYPE  DHT11
#define SOIL_PIN 34

DHT dht(DHTPIN, DHTTYPE);


// ============================================================
//                  RELAY / PUMP CONFIGURATION
// ============================================================

#define RELAY_PIN          27     // safe ESP32 output pin (not a strapping pin)
#define RELAY_ACTIVE_LOW   true   // most cheap relay modules are active-LOW.
                                 // Set false if your module turns ON with HIGH.

// Soil moisture thresholds (%) with hysteresis
const int SOIL_DRY_THRESHOLD = 30;   // below this  -> PUMP ON
const int SOIL_WET_THRESHOLD = 45;   // above this  -> PUMP OFF

// Safety timings
const unsigned long PUMP_MAX_RUNTIME = 60000UL; // 60 s max continuous run
const unsigned long PUMP_MIN_OFFTIME = 10000UL; // 10 s minimum rest between runs


// ============================================================
//                  SX127X REGISTER
// ============================================================

static const uint8_t REG_VERSION = 0x42;


// ============================================================
//                  TIMERS
// ============================================================

unsigned long lastWiFiCheck = 0;
const unsigned long WIFI_CHECK_INTERVAL = 10000;

unsigned long lastDHTRead = 0;
const unsigned long DHT_INTERVAL = 2000;

unsigned long lastSoilRead = 0;
const unsigned long SOIL_INTERVAL = 1000;

float lastTemperature = NAN;
float lastHumidity    = NAN;

int lastSoilRaw     = 0;
int lastSoilPercent = 0;

bool          relayState  = false;   // false = pump OFF
unsigned long pumpOnTime  = 0;
unsigned long pumpOffTime = 0;

const unsigned long HTTP_TIMEOUT = 5000;


// ============================================================
//                  RESET SX127X
// ============================================================

void hardResetSX127x()
{
    pinMode(LORA_RST, OUTPUT);

    digitalWrite(LORA_RST, HIGH);
    delay(10);
    digitalWrite(LORA_RST, LOW);
    delay(10);
    digitalWrite(LORA_RST, HIGH);
    delay(20);
}


// ============================================================
//                  RAW REGISTER ACCESS
// ============================================================

uint8_t rawReadRegister(uint8_t addr)
{
    pinMode(LORA_CS, OUTPUT);
    digitalWrite(LORA_CS, HIGH);

    SPI.beginTransaction(SPISettings(1000000, MSBFIRST, SPI_MODE0));

    digitalWrite(LORA_CS, LOW);
    SPI.transfer(addr & 0x7F);
    uint8_t value = SPI.transfer(0x00);
    digitalWrite(LORA_CS, HIGH);

    SPI.endTransaction();

    return value;
}

void rawWriteRegister(uint8_t addr, uint8_t value)
{
    pinMode(LORA_CS, OUTPUT);
    digitalWrite(LORA_CS, HIGH);

    SPI.beginTransaction(SPISettings(1000000, MSBFIRST, SPI_MODE0));

    digitalWrite(LORA_CS, LOW);
    SPI.transfer(addr | 0x80);
    SPI.transfer(value);
    digitalWrite(LORA_CS, HIGH);

    SPI.endTransaction();
}


// ============================================================
//                  LORA DIAGNOSTIC
// ============================================================

void runDiagnostic()
{
    Serial.println();
    Serial.println("================================");
    Serial.println("SX127x SPI DIAGNOSTIC");
    Serial.println("================================");

    hardResetSX127x();
    rawWriteRegister(0x01, 0x00);
    delay(10);

    uint8_t version = rawReadRegister(REG_VERSION);

    Serial.print("RegVersion = 0x");
    if (version < 0x10) Serial.print("0");
    Serial.println(version, HEX);

    if (version == 0x12) {
        Serial.println("SX1276/SX1278 detected.");
        Serial.println("SPI communication OK.");
    } else if (version == 0x22) {
        Serial.println("SX1272 detected.");
    } else if (version == 0x00) {
        Serial.println("SX127x NOT responding. Check MISO, CS and power.");
    } else if (version == 0xFF) {
        Serial.println("MISO appears floating. Check MISO and module power.");
    } else {
        Serial.println("Unexpected chip version.");
    }

    Serial.println("================================");
    Serial.println();
}


// ============================================================
//                  WIFI CONNECT
// ============================================================

void connectWiFi()
{
    if (WiFi.status() == WL_CONNECTED) return;

    Serial.println();
    Serial.println("Connecting to Wi-Fi...");

    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    int attempts = 0;
    while (WiFi.status() != WL_CONNECTED && attempts < 30) {
        delay(500);
        Serial.print(".");
        attempts++;
    }
    Serial.println();

    if (WiFi.status() == WL_CONNECTED) {
        Serial.println("Wi-Fi connected.");
        Serial.print("ESP32 IP:       ");
        Serial.println(WiFi.localIP());
        Serial.print("Subnet mask:    ");
        Serial.println(WiFi.subnetMask());
        Serial.print("Gateway:        ");
        Serial.println(WiFi.gatewayIP());
        Serial.print("RSSI (Wi-Fi):   ");
        Serial.print(WiFi.RSSI());
        Serial.println(" dBm");
        Serial.print("Flask server:   ");
        Serial.println(SERVER_URL);
    } else {
        Serial.println("Wi-Fi connection failed.");
        Serial.println("Hint: ESP32 only supports 2.4 GHz networks.");
    }
}


// ============================================================
//                  CHECK WIFI
// ============================================================

void checkWiFi()
{
    if (millis() - lastWiFiCheck >= WIFI_CHECK_INTERVAL) {
        lastWiFiCheck = millis();
        if (WiFi.status() != WL_CONNECTED) {
            Serial.println("Wi-Fi disconnected. Reconnecting...");
            connectWiFi();
        }
    }
}


// ============================================================
//                  TEST SERVER REACHABILITY
// ============================================================

bool testServerReachable()
{
    if (WiFi.status() != WL_CONNECTED) return false;

    HTTPClient http;
    http.setConnectTimeout(3000);
    http.setTimeout(3000);

    if (!http.begin(PING_URL)) {
        Serial.println("Ping: http.begin() failed (bad URL).");
        return false;
    }

    int code = http.GET();

    Serial.print("Ping /api/ping -> HTTP ");
    Serial.println(code);

    if (code == 200) {
        Serial.println("Server reachable.");
        http.end();
        return true;
    }

    Serial.print("Ping error: ");
    Serial.println(http.errorToString(code));
    http.end();
    return false;
}


// ============================================================
//                  ESCAPE JSON
// ============================================================

String escapeJson(String input)
{
    input.replace("\\", "\\\\");
    input.replace("\"", "\\\"");
    input.replace("\n", "\\n");
    input.replace("\r", "\\r");
    return input;
}


// ============================================================
//                  SEND DATA TO FLASK
// ============================================================

bool sendDataToServer(
    String payload,
    float temperature,
    float humidity,
    int soilRaw,
    int soilPercent,
    int rssi,
    float snr
)
{
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("Cannot send data. Wi-Fi is disconnected.");
        return false;
    }

    HTTPClient http;
    http.setConnectTimeout(HTTP_TIMEOUT);
    http.setTimeout(HTTP_TIMEOUT);

    if (!http.begin(SERVER_URL)) {
        Serial.println("HTTP begin failed.");
        return false;
    }

    http.addHeader("Content-Type", "application/json");

    String json = "{";

    json += "\"lora_payload\":\"";
    json += escapeJson(payload);
    json += "\",";

    json += "\"temperature\":";
    if (isnan(temperature)) json += "null";
    else                    json += String(temperature, 1);
    json += ",";

    json += "\"humidity\":";
    if (isnan(humidity)) json += "null";
    else                 json += String(humidity, 1);
    json += ",";

    json += "\"soil_raw\":"     + String(soilRaw)      + ",";
    json += "\"soil_percent\":" + String(soilPercent)  + ",";

    // --- Relay / pump state ---
    json += "\"pump_on\":";
    json += (relayState ? "true" : "false");
    json += ",";

    json += "\"rssi\":"         + String(rssi)         + ",";
    json += "\"snr\":"          + String(snr, 2);

    json += "}";

    Serial.println();
    Serial.println("Sending HTTP data:");
    Serial.println(json);

    int httpCode = http.POST(json);

    Serial.print("HTTP code: ");
    Serial.println(httpCode);

    if (httpCode > 0) {
        String response = http.getString();
        Serial.print("Server response: ");
        Serial.println(response);
        http.end();
        return (httpCode >= 200 && httpCode < 300);
    }

    Serial.print("HTTP error: ");
    Serial.println(http.errorToString(httpCode));

    // ---- Helpful hints ----
    if (httpCode == HTTPC_ERROR_CONNECTION_REFUSED) {
        Serial.println(">> Flask is not running, or firewall is blocking port 5000.");
        Serial.println(">> On the PC run:  python flask_server.py");
        Serial.println(">> Allow inbound TCP 5000 in Windows Firewall.");
    } else if (httpCode == HTTPC_ERROR_CONNECTION_LOST) {
        Serial.println(">> Connection dropped. Server may have crashed.");
    }

    http.end();
    return false;
}


// ============================================================
//                  RELAY CONTROL
// ============================================================

void relayWrite(bool on)
{
    if (RELAY_ACTIVE_LOW) digitalWrite(RELAY_PIN, on ? LOW : HIGH);
    else                  digitalWrite(RELAY_PIN, on ? HIGH : LOW);
}

void relayOff()
{
    relayWrite(false);
    relayState  = false;
    pumpOffTime = millis();
}

void relayOn()
{
    relayWrite(true);
    relayState = true;
    pumpOnTime = millis();
}

// Call this every loop() iteration with the latest soil moisture %
void updateRelay(int soilPercent)
{
    unsigned long now = millis();

    // ---- Safety 1: never run the pump forever ----
    if (relayState && (now - pumpOnTime >= PUMP_MAX_RUNTIME)) {
        Serial.println("Relay: MAX RUNTIME reached -> PUMP OFF (safety)");
        relayOff();
        return;
    }

    if (!relayState) {
        // ---- Pump is OFF: should we turn it ON? ----
        if (soilPercent < SOIL_DRY_THRESHOLD &&
            (now - pumpOffTime >= PUMP_MIN_OFFTIME)) {
            Serial.print("Relay: soil DRY (");
            Serial.print(soilPercent);
            Serial.println("%) -> PUMP ON");
            relayOn();
        }
    } else {
        // ---- Pump is ON: should we turn it OFF? ----
        if (soilPercent > SOIL_WET_THRESHOLD) {
            Serial.print("Relay: soil WET (");
            Serial.print(soilPercent);
            Serial.println("%) -> PUMP OFF");
            relayOff();
        }
    }
}


// ============================================================
//                  SETUP
// ============================================================

void setup()
{
    Serial.begin(115200);
    delay(1000);

    Serial.println();
    Serial.println("==========================================");
    Serial.println(" ESP32 LoRa SENSOR GATEWAY");
    Serial.println(" LoRa -> ESP32 -> WiFi -> Flask");
    Serial.println("==========================================");

    dht.begin();
    pinMode(SOIL_PIN, INPUT);

    // ---- Relay / pump ----
    pinMode(RELAY_PIN, OUTPUT);
    relayOff();                 // guarantee pump is OFF at boot
    pumpOffTime = millis();     // start the min-off timer

    SPI.begin(LORA_SCK, LORA_MISO, LORA_MOSI, LORA_CS);

    runDiagnostic();

    LoRa.setPins(LORA_CS, LORA_RST, LORA_DIO0);

    if (!LoRa.begin(433E6)) {
        Serial.println("LoRa initialization FAILED.");
        while (true) delay(1000);
    }

    LoRa.setSyncWord(0x34);
    LoRa.setSpreadingFactor(7);
    LoRa.setSignalBandwidth(125E3);
    LoRa.setCodingRate4(5);
    LoRa.setPreambleLength(16);
    LoRa.enableCrc();
    LoRa.setGain(0);

    Serial.println("LoRa initialized.");

    connectWiFi();

    // ----- First server reachability test -----
    if (WiFi.status() == WL_CONNECTED) {
        testServerReachable();
    }

    Serial.println();
    Serial.println("System ready.");
    Serial.println("Waiting for LoRa packets...");
    Serial.println();
}


// ============================================================
//                  MAIN LOOP
// ============================================================

void loop()
{
    checkWiFi();

    // ---- DHT read on its own schedule ----
    if (millis() - lastDHTRead >= DHT_INTERVAL) {
        lastDHTRead = millis();

        float h = dht.readHumidity();
        float t = dht.readTemperature();

        if (!isnan(h) && !isnan(t)) {
            lastHumidity    = h;
            lastTemperature = t;
        }
    }

    // ---- Soil read + RELAY control on its own schedule ----
    if (millis() - lastSoilRead >= SOIL_INTERVAL) {
        lastSoilRead = millis();

        lastSoilRaw     = analogRead(SOIL_PIN);
        lastSoilPercent = map(lastSoilRaw, 4095, 0, 0, 100);
        lastSoilPercent = constrain(lastSoilPercent, 0, 100);

        updateRelay(lastSoilPercent);
    }

    // ---- Check LoRa ----
    int packetSize = LoRa.parsePacket();
    if (packetSize <= 0) return;

    // ---- Read packet ----
    uint8_t packet[128];
    int n = 0;

    while (LoRa.available() && n < 127) {
        packet[n] = (uint8_t)LoRa.read();
        n++;
    }
    packet[n] = '\0';

    int   rssi = LoRa.packetRssi();
    float snr  = LoRa.packetSnr();

    String payload = "";
    for (int i = 0; i < n; i++) payload += (char)packet[i];

    // ---- Serial debug ----
    Serial.println();
    Serial.println("==========================================");
    Serial.println("        LORA PACKET RECEIVED");
    Serial.println("==========================================");

    Serial.print("Payload: ");
    Serial.println(payload);
    Serial.print("Packet size: ");
    Serial.print(n);
    Serial.println(" bytes");
    Serial.print("RSSI: ");
    Serial.print(rssi);
    Serial.println(" dBm");
    Serial.print("SNR: ");
    Serial.print(snr, 2);
    Serial.println(" dB");

    // ---- Local sensors ----
    float humidity    = lastHumidity;
    float temperature = lastTemperature;

    int soilRaw     = lastSoilRaw;
    int soilPercent = lastSoilPercent;

    Serial.println();
    Serial.println("---------- LOCAL SENSORS ----------");

    if (isnan(temperature) || isnan(humidity)) {
        Serial.println("DHT11: ERROR (using previous valid value)");
    } else {
        Serial.print("Temperature: ");
        Serial.print(temperature, 1);
        Serial.println(" °C");
        Serial.print("Humidity: ");
        Serial.print(humidity, 1);
        Serial.println(" %");
    }

    Serial.print("Soil Raw: ");
    Serial.println(soilRaw);
    Serial.print("Soil Moisture: ");
    Serial.print(soilPercent);
    Serial.println(" %");

    Serial.print("Pump Relay: ");
    Serial.println(relayState ? "ON" : "OFF");

    Serial.println("-----------------------------------");

    // ---- Send to Flask ----
    bool success = sendDataToServer(
        payload, temperature, humidity,
        soilRaw, soilPercent, rssi, snr
    );

    if (success) {
        Serial.println(">>> Data successfully sent to Flask.");
    } else {
        Serial.println(">>> Failed to send data to Flask.");
    }

    Serial.println("==========================================");
    Serial.println();
}

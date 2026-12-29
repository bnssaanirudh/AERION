#pragma once
// Copy to firmware/wifi_secrets.h locally (gitignored) or pass build_flags.
// NEVER commit real Wi-Fi credentials or pre-shared keys (PSKs).
#define AERION_WIFI_SSID ""
#define AERION_WIFI_PASS ""
#define AERION_GW_HOST   "192.168.1.100"
#define AERION_GW_PORT   9130
// 64 hex chars = 32-byte CSPRNG PSK for ASV9 authenticated sessions.
// Generate with: python -c "import secrets; print(secrets.token_hex(32))"
#define AERION_PSK_HEX   ""

// TLS environment: provision a PEM CA trust anchor; never disable certificate verification.
#define AERION_TLS_PORT 9140
#define AERION_TLS_CA ""

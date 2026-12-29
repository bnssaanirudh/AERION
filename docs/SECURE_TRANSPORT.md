# RC2 development: secure Wi-Fi transport

The opt-in **TLS Wi-Fi firmware environment** (`esp32dev_wifi_tls`) sends existing PacketV2 requests inside ASV9 over a certificate-verified TLS TCP channel. This changes the transport; previous UDP performance numbers do not establish TLS latency, energy, deadline success, or radio behavior. The default model in the model registry remains unchanged.

## Protocol

The TLS listener requires TLS 1.2 or newer. Application frames use an unsigned big-endian 16-bit size, capped at 1,271 bytes. On each connection the server sends `AC10` + 16 random challenge bytes. The client sends `AH10` + 1-byte ASCII identity length + identity + 16 random client nonce + HMAC-SHA256 over `AERION-TLS-AUTH:` + challenge + hello body. The gateway verifies this proof before creating the ASV9 session. The server returns `AS10` + 8-byte session ID; both endpoints derive the existing HKDF session key from the client nonce and server challenge. Requests use ASV9 HMAC and per-session sequence numbers; responses (including zero-length response for telemetry) are protected by TLS. The listener rejects cross-connection session IDs, replay, invalid HMAC and malformed lengths. Connection count and idle reads are bounded.

The existing authenticated UDP environment (`esp32dev_wifi_orient_robust`) is preserved. The original unauthenticated UDP path is only selectable through `esp32dev_wifi_legacy_udp` for isolated legacy tests; there is no automatic TLS-to-UDP fallback.

## Hardware-free verification

Run `python -m unittest discover -s tests -p test_tls_gateway.py -v` with the host developer dependencies. These are real localhost TLS tests with temporary credentials. No board or purchased certificate is required.

## Optional reference: physical provisioning (out of scope)

1. Obtain a server certificate and matching key from a trusted local or organizational CA. The DNS hostname must be in the certificate SAN; ensure the ESP32 resolves it and can synchronize its wall clock (NTP is configurable). Do not disable certificate validation.
2. Generate a random 32-byte fleet PSK using a secure random generator; provision the same 64 hex characters in the host environment variable `AERION_PSK_HEX` and in local, gitignored `firmware/wifi_secrets.h`. Protect both the PSK and private key. Do not commit either.
3. Copy the example local firmware configuration and set Wi-Fi credentials, gateway DNS hostname, `AERION_TLS_CA` as the PEM CA certificate C string, `AERION_TLS_PORT` (9140), and the PSK as above.
4. Run the listener with the matching model and certificate paths:

   ```sh
   python -m aerion.tls_gateway --bind 0.0.0.0 --port 9140 --cert /path/to/server-cert.pem --key /path/to/server-key.pem --model orient_robust_uci_clean
   ```

   Restrict the port to the intended private test network using the OS firewall.
5. Export weights as described in the firmware README and flash the secure Wi-Fi environment with PlatformIO. Use the serial W/S diagnostics to observe clock sync and acknowledged windows. On failure the firmware uses local inference; it never silently downgrades to plaintext.

## Evidence and limits

- Local tests exercise actual certificate-verified loopback TLS sockets, rejection of wrong hostname/untrusted certificate, incorrect PSK, challenge replay, packet replay/tamper and cross-connection session misuse. C++ host vectors use OpenSSL and compare ASV9 bytes against Python. ESP32 reuses the RC2 mbedTLS ASV9 primitives; firmware compilation and physical testing are separate gates.
- The fleet PSK authenticates membership, not a unique device principal; another member of the same fleet can claim another device identity. Device-exclusive credentials, key rotation and revocation are future work. TLS is server-certificate authenticated, not mutual certificate TLS or DTLS.
- TLS connection setup can block the acquisition loop and exceeds the normal inference deadline in some conditions. No claim of bounded radio latency, reliable 50 Hz sampling under reconnects, or TLS deadline parity until physical tests. This implementation does not add TLS packet overhead to historical UDP simulation results.
- TLS listener is a standalone CLI; dashboard, Docker integration, and historical raw UDP tests have not been migrated to it.
- The 15 physical stages remain pending. Historical stage 13 tests UDP; run a separate TLS authenticated exchange with captured redacted logs and latency before claiming secure deployment. No physical hardware was attached in the review environment.

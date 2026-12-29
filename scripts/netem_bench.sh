#!/usr/bin/env bash
# Controlled Linux tc netem benchmark helper for AERION v0.7.3.
# Requires Linux with iproute2 and CAP_NET_ADMIN (e.g., sudo on a test host/VM).
# Never run on a production interface; defaults to loopback `lo`.
set -euo pipefail

IFACE="${1:-lo}"
MODE="${2:-status}"   # apply | clear | status
RATE="${3:-128kbit}"
DELAY="${4:-20ms}"
JITTER="${5:-5ms}"
LOSS="${6:-5%}"

if ! command -v tc >/dev/null 2>&1; then
  echo "tc (iproute2) not available" >&2
  exit 1
fi

case "$MODE" in
  apply)
    tc qdisc replace dev "$IFACE" root netem \
      rate "$RATE" delay "$DELAY" "$JITTER" loss random "$LOSS"
    echo "Applied netem on $IFACE: rate=$RATE delay=$DELAY jitter=$JITTER loss=$LOSS"
    ;;
  clear)
    tc qdisc del dev "$IFACE" root || true
    echo "Cleared netem on $IFACE"
    ;;
  status)
    tc qdisc show dev "$IFACE"
    ;;
  *)
    echo "Usage: $0 [iface] [apply|clear|status] [rate] [delay] [jitter] [loss]" >&2
    exit 2
    ;;
esac

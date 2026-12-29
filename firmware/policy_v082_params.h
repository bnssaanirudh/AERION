#pragma once
// Auto-generated calibration constants for AERION v0.8.2
// model_id: orient_robust_uci_clean  val_n: 1775
#include <stdint.h>

namespace aerion {
namespace policy_v082_cfg {
static const float kTemp8 = 1.20173706f;
static const float kTemp24 = 1.47292932f;
static const float kTemp48 = 1.68258696f;
static const float kEdge0 = 0.550000f;
static const float kEdge1 = 0.750000f;
static const float kEdge2 = 0.900000f;
static const float kGain8To24[4] = {0.07724810f, -0.02149869f, 0.00011343f, 0.00002766f};
static const float kGain8To48[4] = {0.10598592f, -0.02154747f, -0.00999149f, -0.00079989f};
static const float kGain24To48[4] = {-0.00011737f, -0.00814278f, 0.00277734f, -0.00000975f};
static const float kLambdaBw = 0.005000f;
static const float kLambdaLat = 0.005000f;
static const float kLambdaRtx = 0.008000f;
static const float kSigma = 1.500000f;
static const float kSigmaUncertain = 2.500000f;
static const float kHysteresisMargin = 0.004000f;
static const int kHysteresisCooldown = 2;
static const int kMaxRetryCap = 2;
static const float kFallbackLossUcb = 0.720000f;
static const int kFallbackConsecLosses = 4;
static const int kFallbackProbeInterval = 4;
static const float kRetryOverheadSlackMs = 8.000000f;
} // namespace policy_v082_cfg
} // namespace aerion

#version 460
// A pixel program a driver works on for a while (`refused.rs`): much arithmetic, none of which can be left out. The number makes it another program each time.
layout(location = 0) out vec4 o;
const uint OTHER = 0x5EED5EEDu;
#define A(k) p = sin(p.yzwx * (1.7 + k) + q) + vec4(fract(p.wzyx * 43.7 + float(k)).xyz, dot(p, q)); q = mix(q.wxyz, p * p.zxyw + inversesqrt(abs(q) + 0.01), 0.37 + 0.001 * k); if (q.x > p.y) q += cos(p * float(k)); else p -= exp2(-abs(q.yxwz));
#define B(k) A(k) A(k + 1) A(k + 2) A(k + 3) A(k + 4) A(k + 5) A(k + 6) A(k + 7)
#define C(k) B(k) B(k + 8) B(k + 16) B(k + 24)
void main() {
    vec4 p = gl_FragCoord.xyxy * 0.001 + float(OTHER & 0xFFFFu), q = p.wzxy;
    C(0) C(32) C(64) C(96)
    o = p + q;
}

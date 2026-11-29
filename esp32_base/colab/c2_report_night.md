# C2 night report (written ~03:25 UTC; the candidate list is done; full-length phase running on duet2)

Numbers first. Session: duet2 (T4) for everything. duet4 (L4) was not used: Drive was not mounted.
Live data: R/status/night/c2_items/<id>.json, heartbeat R/status/night/c2_duet2.json.
Screen = most vocal 60 s after a full Demucs separation. w50 = share of voiced frames within 50 cents. oct = octave errors.
thirds = residual offset per third (ms).

| candidate | outcome | screen share / voiced | voice_a | voice_b | time |
|---|---|---|---|---|---|
| mason_down_in_the_valley | accepted, 2 voices (batch 2) | 0.966 / 0.896 (fixed window) | k-12 w50 0.947 oct 0.3% | k-12 w50 0.939 oct 0.2% | 238 s |
| hamel_danny_boy | accepted, 2 voices (re-screened) | 1.0 / 0.859 | k0 w50 0.909 oct 0 thirds 0/0/-1 | k0 w50 0.91 oct 0 thirds 0/0/0 | 220 s |
| woodward_let_me_down | accepted, 2 voices (voices redone with alignment fix) | 0.505 / 0.787 | k0 w50 0.919 oct 0.1% thirds 1/-2/0 | k0 w50 0.917 oct 0.1% thirds 1/0/1 | 146 s |
| heinrich_redeemer | accepted, 2 voices | 0.937 / 0.89 | k-12 w50 0.96 oct 0.3% thirds 5/-5/2 | k-12 w50 0.961 oct 0.3% thirds 2/-2/1 | 241 s |
| frost_who | accepted, original voice only | 0.647 / 0.795 | FAIL: w50 0.857, thirds 0/10/-8 | FAIL: w50 0.891, residual offset > 2 ms | 144 s |
| miller_lost_chord | accepted, original voice only | 0.989 / 0.851 | FAIL: octave errors 5.8% (w50 0.925) | FAIL: octave errors 6.1% (w50 0.929) | 243 s |
| woodward_the_gloaming | rejected | 0.037 / 0.702 | | | 57 s |
| gts_juhuatai, gts_chuanqi, gts_my_heart_will_go_on, gts_shallow, gts_congcong_nanian | skipped | | | | |

GTSinger skip reason: every phrase's JSON/MusicXML/TextGrid starts at 0 s / measure 1, and the dataset gives no position in the song.

Earlier songs: frost_dreamers and makemi_scarborough_fair (both voices).

Full-length phase: every manifest song with vocals_vc DONE goes to R/vocals_vc/<id>/full/<voice>.wav, with vc_full.json
and FULL_DONE (same gates). That is 8 songs; about 2-2.5 min per voice on T4.

Alignment: Seed-VC's timing error has a slope (n//320+1 content frames spread over the file) and steps at its 30 s
Whisper chunk joins. It now gets a windowed (8 s / 4 s) offset curve and re-timing on a 4x soxr copy. That fixed Woodward
(thirds 6/-4/-7 -> 1/-2/0 ms) but not frost_who (a band mix, 0/10/-8 ms). The checks were not loosened.

Time per song: about 4 min (separation about 1-2 min, two conversions about 1 min each). Owner files: R/input_song/ was empty all night so far.

Nobody has heard any of it. Full-length results are not verified by C2.

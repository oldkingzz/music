// Duet 1.0 page: panels, words in two languages, input (file, demo, microphone, computer keys), prisms, the feel
// pad, fine sliders, like/dislike with the learning curve, the old-vs-new switch, Infinite Hold, the tension chart
// and the device preview. Talks to the other page modules only through the interfaces in V1_CONTRACT.md section 8:
// DuetV1.api (server), DuetV1.audio (sound), DuetV1.scene (the ring picture). Owns requestAnimationFrame.
//
// Under node (tests) nothing starts by itself: the test sets DuetV1.ui._env and calls DuetV1.ui.init().
(function (root) {
  "use strict";
  var DuetV1 = root.DuetV1 = root.DuetV1 || {};

  // ------------------------------------------------------------ fixed lists
  var STEMS = ["melody", "harmony", "chords", "bass", "source", "air"];
  var NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
  var FRAMES_HZ = 20;
  var RENDER_DEBOUNCE_MS = 350;
  var MIC_MAX_S = 60;
  // computer key -> semitones above the key's home note (white keys walk the major scale, black keys fill in)
  var KEYMAP = { a: 0, s: 2, d: 4, f: 5, g: 7, h: 9, j: 11, k: 12, w: 1, e: 3, t: 6, y: 8, u: 10 };
  var KEY_ORDER = ["a", "w", "s", "e", "d", "f", "t", "g", "y", "h", "u", "j", "k"];

  // Every element the page uses, looked up once at init. Dynamic names are listed here too.
  var IDS = [
    "t-brand", "t-tagline", "status", "status-text", "lang-group", "lang-zh", "lang-en",
    "top", "main-grid", "guide-btn", "welcome", "welcome-panel", "welcome-title", "welcome-close", "welcome-body",
    "t-in-h", "drop", "t-drop", "file-btn", "file-input", "t-demos-h", "demo-0", "demo-1", "demo-2",
    "t-mic-h", "mic-btn", "mic-time", "t-mic-help", "in-msg",
    "t-keys-h", "keys-canvas", "keys-oct", "kv-group", "kv-061", "kv-v1", "t-keys-help",
    "t-scene-h", "scene-canvas", "t-ro-chord", "ro-chord", "t-ro-key", "ro-key", "t-ro-tempo", "ro-tempo",
    "t-ro-time", "ro-time", "t-scene-help", "play-btn", "stems-group",
    "stem-melody", "stem-harmony", "stem-chords", "stem-bass", "stem-source", "stem-air", "t-stems-help",
    "t-now-h", "t-prisms-h", "prism-0", "prism-1", "prism-2", "prism-3",
    "prism-0-t", "prism-1-t", "prism-2-t", "prism-3-t", "prism-0-d", "prism-1-d", "prism-2-d", "prism-3-d",
    "t-pad-h", "t-pad-y0", "t-pad-y", "t-pad-y1", "pad-canvas", "t-pad-x0", "t-pad-x", "t-pad-x1", "t-pad-help",
    "fine", "t-fine",
    "t-sl-tempo", "sl-tempo", "out-tempo", "t-sl-transpose", "sl-transpose", "out-transpose",
    "t-sl-warmth", "sl-warmth", "out-warmth", "t-sl-perc", "sl-perc", "out-perc",
    "t-sl-density", "sl-density", "out-density", "t-sl-space", "sl-space", "out-space",
    "t-sl-air", "sl-air", "out-air", "t-sel-airkind", "sel-airkind", "opt-air-none", "opt-air-rain", "opt-air-room",
    "t-fb-h", "like-btn", "dislike-btn", "curve-canvas", "fb-note",
    "t-ab-h", "ab-btn", "ab-group", "ab-061", "ab-v1", "t-ab-help",
    "t-hold-h", "hold-btn", "hold-stop", "hold-range", "t-hold-help",
    "t-chart-h", "t-leg-t", "t-leg-s", "chart-canvas",
    "t-dev-h", "oled-canvas", "servo-canvas", "servo-out", "dev-caption"
  ];

  // ------------------------------------------------------------ words
  var DICT = {
    title: { zh: "Duet 1.0", en: "Duet 1.0" },
    tagline: { zh: "放进一首歌或一段旋律，它会听出底下的和声，再按你此刻的状态重新编排。",
               en: "Give it a song or a melody. It hears the harmony underneath and re-arranges the piece for how you feel right now." },
    lang_group: { zh: "语言", en: "Language" },
    in_h: { zh: "输入", en: "Input" },
    drop: { zh: "把 WAV、MP3 或 .mid 乐谱文件拖到这里", en: "Drop a WAV, MP3 or .mid score file here" },
    drop_over: { zh: "松开就开始分析", en: "Let go to start" },
    file: { zh: "选择文件", en: "Choose a file" },
    demos_h: { zh: "示例", en: "Examples" },
    mic_h: { zh: "哼一段", en: "Hum something" },
    mic_start: { zh: "开始录音", en: "Start recording" },
    mic_stop: { zh: "停止并分析", en: "Stop and use it" },
    mic_wait: { zh: "正在打开麦克风…", en: "Opening the microphone…" },
    mic_help: { zh: "对着麦克风哼或唱，最长 60 秒。", en: "Hum or sing into the microphone, up to 60 seconds." },
    mic_denied: { zh: "麦克风没有打开。请在浏览器地址栏旁允许使用麦克风，再试一次。",
                  en: "The microphone did not open. Allow it next to the address bar and try again." },
    bad_file: { zh: "只能用 WAV、MP3、FLAC 或 M4A 音频文件。", en: "Please use a WAV, MP3, FLAC or M4A audio file." },
    too_big: { zh: "这个文件太大了（{mb} MB），最多 40 MB。可以先剪短一点再放进来。", en: "This file is too large ({mb} MB); the limit is 40 MB. Trim it a little and try again." },
    keys_h: { zh: "电脑键盘弹奏", en: "Play on the computer keys" },
    keys_canvas: { zh: "两个八度的键盘，标出了对应的电脑按键", en: "Two-octave keyboard showing which computer key plays which note" },
    keys_help: { zh: "A S D F G H J K 弹从主音开始的音阶，W E T Y U 是黑键，Z / X 降低 / 升高一个八度。它会在你弹的音下面配上和声。",
                 en: "A S D F G H J K play the scale from the key's home note, W E T Y U the black keys, Z / X shift an octave down / up. It adds harmony under each note you play." },
    keys_oct: { zh: "八度 {n}", en: "Octave {n}" },
    kv_group: { zh: "键盘的声音", en: "Keyboard sound" },
    kv_061: { zh: "0.6.1 的声音", en: "0.6.1 sound" },
    kv_v1: { zh: "Duet 1.0", en: "Duet 1.0" },
    scene_h: { zh: "和声观测台", en: "Harmony observatory" },
    scene_canvas: { zh: "三维圆环：内圈旋律，中圈和声，外圈低音，最外一圈是张力", en: "Rings in 3D: melody inside, harmony in the middle, bass outside, tension as the outer halo" },
    ro_chord: { zh: "和弦", en: "Chord" },
    ro_key: { zh: "调", en: "Key" },
    ro_tempo: { zh: "速度", en: "Tempo" },
    ro_time: { zh: "位置", en: "Position" },
    tempo_val: { zh: "{n} 拍/分", en: "{n} bpm" },
    scene_help: { zh: "拖动旋转，按住 ⌘ 滚动缩放，点环静音。", en: "Drag to turn, hold ⌘ and scroll to zoom, click a ring to mute it." },
    play: { zh: "播放", en: "Play" },
    stop: { zh: "停止", en: "Stop" },
    stems_group: { zh: "声部", en: "Parts" },
    stems_help: { zh: "点声部名静音，按住 Option 再点只听这一个。", en: "Click a part to mute it; Option-click to hear only that part." },
    stem_melody: { zh: "旋律", en: "Melody" },
    stem_harmony: { zh: "和声", en: "Harmony" },
    stem_chords: { zh: "和弦", en: "Chords" },
    stem_bass: { zh: "低音", en: "Bass" },
    stem_source: { zh: "原曲", en: "Original" },
    stem_air: { zh: "环境声", en: "Ambience" },
    now_h: { zh: "此刻", en: "Now" },
    prisms_h: { zh: "四种此刻：同一首曲子，换一种心情", en: "Four moods of now: one piece, another feel" },
    prism_morning: { zh: "清晨", en: "Morning" },
    prism_focus: { zh: "专注", en: "Focus" },
    prism_rainy: { zh: "雨天", en: "Rainy" },
    prism_night: { zh: "深夜", en: "Night" },
    pad_h: { zh: "手感板", en: "Feel pad" },
    pad_canvas: { zh: "手感板：左右是冷暖，上下是从安静到忙碌。可以用方向键移动。",
                  en: "Feel pad: left to right is cold to warm, bottom to top is calm to busy. Arrow keys move it too." },
    pad_x: { zh: "色温", en: "Colour temperature" },
    pad_x0: { zh: "冷", en: "Cold" },
    pad_x1: { zh: "暖", en: "Warm" },
    pad_y: { zh: "忙碌", en: "Busyness" },
    pad_y0: { zh: "静", en: "Calm" },
    pad_y1: { zh: "忙", en: "Busy" },
    pad_help: { zh: "拖动圆点：左右是冷暖，上下是从安静到忙碌。松手后它会重新编排。",
                en: "Drag the dot: left to right is cold to warm, bottom to top is calm to busy. It re-arranges when you let go." },
    fine: { zh: "细调", en: "Fine tune" },
    sl_tempo: { zh: "速度", en: "Speed" },
    sl_transpose: { zh: "移调", en: "Transpose" },
    sl_warmth: { zh: "温暖", en: "Warmth" },
    sl_perc: { zh: "鼓点", en: "Percussion" },
    sl_density: { zh: "密度", en: "Density" },
    sl_space: { zh: "空间感", en: "Space" },
    sl_air: { zh: "环境声", en: "Ambience" },
    sel_airkind: { zh: "环境声种类", en: "Ambience type" },
    air_none: { zh: "无", en: "None" },
    air_rain: { zh: "雨", en: "Rain" },
    air_room: { zh: "房间", en: "Room" },
    semi: { zh: "{n} 半音", en: "{n} st" },
    fb_h: { zh: "告诉它", en: "Tell it" },
    like: { zh: "舒服", en: "Feels good" },
    dislike: { zh: "换个味", en: "Change it" },
    curve_canvas: { zh: "学习曲线：每次反馈后的得分", en: "Learning curve: score after each answer" },
    fb_empty: { zh: "还没有反馈。听一会儿，觉得舒服或想换，就按一下。", en: "No answers yet. Listen for a while, then press one of the two." },
    fb_count: { zh: "已反馈 {n} 次。曲线是它对你口味的把握，越高越合拍。", en: "{n} answers so far. The curve is how well it has your taste; higher is closer." },
    fb_count_one: { zh: "已反馈 1 次。曲线是它对你口味的把握，越高越合拍。", en: "1 answer so far. The curve is how well it has your taste; higher is closer." },
    fb_variant: { zh: "换成了第 {n} 种做法。", en: "Switched to variant {n}." },
    ab_h: { zh: "新旧对比", en: "Old vs new" },
    ab_btn: { zh: "做对比", en: "Make the comparison" },
    ab_redo: { zh: "重新对比", en: "Compare again" },
    ab_group: { zh: "对比", en: "Comparison" },
    ab_061: { zh: "CDR 0.6.1", en: "CDR 0.6.1" },
    ab_v1: { zh: "Duet 1.0", en: "Duet 1.0" },
    ab_help: { zh: "同一段旋律的两种做法：0.6.1 只在旋律下面加三度，1.0 是完整编排。切换时从同一个位置接着放。",
               en: "The same melody done two ways: 0.6.1 adds a third below the tune, 1.0 is the full arrangement. Switching keeps your place." },
    hold_h: { zh: "无限延展", en: "Infinite Hold" },
    hold_btn: { zh: "延展这一段", en: "Hold this" },
    hold_stop: { zh: "回到整首", en: "Back to the whole piece" },
    hold_help: { zh: "在下方张力图上拖出几个小节，再按“延展这一段”。它会一遍遍循环，每一遍都换一点编排。",
                 en: "Drag across a few bars on the tension chart below, then press Hold this. It keeps looping, a little different each pass." },
    hold_range: { zh: "第 {a}–{b} 小节", en: "Bars {a}–{b}" },
    hold_pass: { zh: "，第 {n} 遍", en: ", pass {n}" },
    chart_h: { zh: "张力与意外", en: "Tension and surprise" },
    chart_canvas: { zh: "整首曲子每一拍的张力和意外，下方是和弦名。拖动可以选出小节。",
                    en: "Tension and surprise for every beat of the piece, chord names below. Drag to pick bars." },
    leg_t: { zh: "张力：和声想往前走的拉力", en: "Tension: how hard the harmony pulls forward" },
    leg_s: { zh: "意外：这个和弦有多出乎预料", en: "Surprise: how unexpected this chord is" },
    chart_empty: { zh: "放进一首曲子后，这里会画出它每一拍的张力。", en: "Once a piece is in, its tension for every beat appears here." },
    dev_h: { zh: "设备预览", en: "Device preview" },
    oled_canvas: { zh: "128×64 小屏幕上显示的四行字", en: "The four lines on the 128×64 screen" },
    servo_canvas: { zh: "舵机指针，70° 到 110° 之间摆动", en: "Servo pointer, swinging between 70° and 110°" },
    servo_out: { zh: "舵机 {n}°", en: "Servo {n}°" },
    dev_preview: { zh: "预览：同一帧数据在板子上会是这个样子。", en: "Preview: what the same frame would look like on the board." },
    dev_not_yet: { zh: "预览。板子固件还不认这两条指令。", en: "Preview. The board firmware does not handle these yet." },
    st_connecting: { zh: "正在连接…", en: "Connecting…" },
    st_offline: { zh: "连不上本机服务。确认它在运行，然后刷新页面。", en: "Cannot reach the local service. Check it is running, then reload." },
    st_idle: { zh: "选一首示例，或者放进你自己的音频。", en: "Pick an example, or bring your own audio." },
    st_upload: { zh: "正在上传… {n} 秒", en: "Uploading… {n} s" },
    st_analyse: { zh: "正在分析：找拍子、调和旋律… {n} 秒", en: "Analysing: finding the beat, key and melody… {n} s" },
    st_render: { zh: "正在重新编排… {n} 秒", en: "Re-arranging… {n} s" },
    st_load: { zh: "正在载入声音… {n} 秒", en: "Loading the sound… {n} s" },
    st_ab: { zh: "正在做新旧两个版本… {n} 秒", en: "Making the old and new versions… {n} s" },
    st_hold: { zh: "正在准备循环… {n} 秒", en: "Preparing the loop… {n} s" },
    st_ready: { zh: "好了：{name}", en: "Ready: {name}" },
    st_rec: { zh: "正在录音 {n} 秒", en: "Recording {n} s" },
    st_press_play: { zh: "声音还没打开：按一下「播放」就开始。", en: "Sound is not on yet: press Play to start." },
    st_error: { zh: "刚才那一步没成功，已经记下。可以再试一次。", en: "That step did not work; it has been noted. Try again." },
    key_major: { zh: "{k} 大调", en: "{k} major" },
    key_minor: { zh: "{k} 小调", en: "{k} minor" },
    mic_name: { zh: "录音", en: "Recording" },

    // ---- welcome panel (使用说明 / Guide). Area names reuse the page's own label keys (WELCOME_AREAS below).
    guide_btn: { zh: "使用说明", en: "Guide" },
    w_title: { zh: "使用说明", en: "Guide" },
    w_close: { zh: "关闭", en: "Close" },
    w_intro: { zh: "Duet 1.0 在你的电脑上运行：放进一首歌或一段旋律，它会认出底下的和弦，再按你选的心情重新编排，边听边改。",
               en: "Duet 1.0 runs on your computer: give it a song or a melody, it finds the chords underneath and re-arranges the piece for the mood you pick, while you listen." },
    w_start_h: { zh: "先试这三步", en: "Start here in three steps" },
    w_step1: { zh: "在左边「示例」里点「{demo}」。分析完它会自动开始放；如果顶部的状态栏说声音还没打开，就按中间的「播放」。",
               en: "Under Examples on the left, click \u201c{demo}\u201d. It starts playing once the analysis is done; if the status line at the top says the sound is not on yet, press Play in the middle." },
    w_step2: { zh: "在右边点棱镜(prism，一组现成的设置)「{a}」，听一会儿，再点「{b}」。每点一次，它都按新的设置重新编排整首，几秒后从刚才的位置接着放。",
               en: "On the right, click the prism (a ready-made set of settings) \u201c{a}\u201d, listen for a while, then click \u201c{b}\u201d. Each click re-arranges the whole piece with new settings and carries on from the same place a few seconds later." },
    w_step3: { zh: "在「新旧对比」里先按「做对比」，等它做好两个版本，再在「CDR 0.6.1」和「Duet 1.0」之间来回切换。",
               en: "Under Old vs new, first press Make the comparison, wait until both versions are made, then switch back and forth between CDR 0.6.1 and Duet 1.0." },
    w_demo_pop: { zh: "原创流行", en: "Original pop" },
    w_areas_h: { zh: "页面上的每一块", en: "Every part of the page" },
    w_try: { zh: "试试：", en: "Try: " },
    w_lang_name: { zh: "中文 / English", en: "中文 / English" },
    w_lang_what: { zh: "切换页面上的文字。网址后面加 ?lang=en 会直接用英文打开。",
                   en: "Switches the words on the page. Adding ?lang=en to the address opens it in English." },
    w_lang_try: { zh: "切到 English 看一眼，再切回来。", en: "Switch to 中文 and back." },
    w_file_what: { zh: "把自己的音频文件（WAV、MP3、FLAC、M4A 等）或 .mid 乐谱文件拖进这个按钮所在的虚线框，或者点按钮去选，最大 40 MB。放进来后它先找拍子、调和旋律，然后自动开始放。",
                   en: "Drag your own audio file (WAV, MP3, FLAC, M4A and similar) or a .mid score file into the dashed box around this button, or click the button to pick one; up to 40 MB. It finds the beat, key and melody, then starts playing." },
    w_file_try: { zh: "放一首你熟悉的歌，看它认出的调和和弦对不对。", en: "Bring a song you know well and see whether the key and chords it finds are right." },
    w_demos_what: { zh: "三首内置的曲子：一首巴赫众赞歌、一首原创流行、一首原创爵士。点一下就打开并开始放。",
                    en: "Three built-in pieces: a Bach chorale, an original pop song and an original jazz tune. One click opens it and starts playing." },
    w_demos_try: { zh: "三首都点开听一会儿，比较观测台上圆环的样子。", en: "Open all three for a while and compare how the rings look." },
    w_mic_what: { zh: "点「开始录音」，对着麦克风哼或唱，最长 60 秒；再点「停止并分析」，录音会像拖进来的文件一样被分析。开始录音前，它会先停下正在放的音乐，免得录进去。",
                  en: "Press Start recording and hum or sing into the microphone, up to 60 seconds; press Stop and use it and the recording is analysed like a dropped file. Music that is playing stops first, so it does not end up in the recording." },
    w_mic_try: { zh: "哼一句简单的旋律。", en: "Hum a simple tune." },
    w_keys_what: { zh: "画面上是两个八度的琴键，标着对应的电脑按键。A S D F G H J K 弹从主音(tonic，这首曲子的调的起点音)开始的音阶，W E T Y U 是黑键，Z / X 降低 / 升高一个八度(octave，从一个音到高一倍的同名音)；也可以用鼠标点琴键。按下去先响你弹的音，紧接着配上和声。",
                   en: "Two octaves of keys, each marked with the computer key that plays it. A S D F G H J K play the scale from the tonic (the home note of the piece's key), W E T Y U the black keys, Z / X shift an octave down / up; you can also click the keys. Your note sounds at once, the harmony under it follows right after." },
    w_keys_try: { zh: "放着曲子的时候按 A、D、G，听它配上的和声。", en: "While a piece plays, press A, D and G and listen to the harmony it adds." },
    w_kv_what: { zh: "选键盘怎么响：「0.6.1 的声音」是旧版本，音色(timbre，声音的质感)朴素，只在你弹的音下面加一个三度(third，往下隔一个音的那个音)；「Duet 1.0」音色更暖，配上两三个和弦音。只影响你在键盘上弹的，不影响曲子本身。",
                 en: "Picks how the keyboard plays: 0.6.1 sound is the old version, a plain sound that adds just a third below your note; Duet 1.0 is a warmer sound with two or three chord notes under it. It changes only what you play on the keys, not the piece." },
    w_kv_try: { zh: "同一个音在两种音色下各弹一次。", en: "Play the same note with each sound." },
    w_scene_what: { zh: "一组会转的圆环：转一整圈是整首曲子，正对你的竖线是“现在”。从里到外是旋律、和声（含和弦）、低音，最外圈是张力(tension，和声想往前走的拉力)，超过 0.6 时这一圈会变粗、变红。",
                    en: "A set of turning rings: one full turn is the whole piece, the upright line facing you is \u201cnow\u201d. From the inside out: melody, harmony (with the chords), bass, and outermost the tension (how hard the harmony pulls forward); above 0.6 that ring gets thicker and turns red." },
    w_scene_how: { zh: "点一个环把它静音(mute，暂时不出声)，再点一次恢复；按住 Option 点（或者长按）是独奏(solo，只听这一个)；拖动旋转，按住 ⌘ 滚动缩放，双击回到原来的角度。点最外圈会一起静音原曲和环境声。和声环上的小格是每一拍的和弦，颜色是和弦功能(function，和弦在调里的作用：主是稳定，下属是离开，属是想回去)，图例在左下角；左上角是当前的和弦、调、速度和位置。",
                   en: "Click a ring to mute it, click again to bring it back; Option-click (or a long press) solos it, so you hear only that one; drag to turn, hold \u2318 and scroll to zoom, double-click to reset the view. Clicking the outer ring mutes the original and the ambience together. The cells on the harmony ring are the chord of each beat, coloured by function (the chord's role in the key: tonic is at rest, subdominant moves away, dominant wants to go home), legend at the bottom left; the top left shows the current chord, key, tempo and position." },
    w_scene_try: { zh: "放的时候按住 Option 点和声那一圈（从里往外第二圈），只听和声。", en: "While it plays, Option-click the harmony ring (second from the inside) to hear only the harmony." },
    w_play_what: { zh: "开始或停止播放。停下后再按，从停下的地方接着放。", en: "Starts or stops playback. Pressed again after a stop, it carries on from where it stopped." },
    w_play_try: { zh: "在一句中间停下，再按一次接着放。", en: "Stop in the middle of a phrase, then press it again." },
    w_stems_what: { zh: "六个声部(part，同时进行的一条声音)，每个一个按钮，左边色条和观测台上对应圆环的颜色一样。点一下静音这个声部，按住 Option（或 Shift）点只听这一个。「原曲」是你放进来的原始声音，「环境声」是雨声或房间声。",
                    en: "Six parts (lines of sound running at the same time), one button each; the colour bar on the left matches that part's ring. Click to mute a part, Option-click (or Shift-click) to hear only that one. Original is the sound you brought in, Ambience is rain or room sound." },
    w_stems_try: { zh: "按住 Option 点「低音」，听低音自己怎么走。", en: "Option-click Bass and listen to the bass line on its own." },
    w_chart_what: { zh: "整首曲子每一拍的张力（深色粗线，超过 0.6 的部分是红色，灰色虚线就是 0.6）和意外(surprise，这个和弦有多出乎预料，灰色细线)；下面一行是和弦名，蓝色竖线是正在放的位置。",
                    en: "Tension for every beat of the piece (the thick dark line, red where it is above 0.6; the dashed grey line is 0.6) and surprise (how unexpected the chord is, the thin grey line); chord names along the bottom, the blue upright line is where playback is." },
    w_chart_how: { zh: "在图上按住拖动，可以选出几个小节(bar，按拍子分出的一小段，这里一格一个)，给「延展这一段」用。", en: "Press and drag on the chart to pick a few bars for Hold this." },
    w_chart_try: { zh: "在一段红线上拖出两三个小节。", en: "Drag across two or three bars where the line is red." },
    w_dev_what: { zh: "模拟板子上的两样东西：一块 128×64 的小屏幕(OLED)上的四行字，和一个舵机(servo，能转到指定角度的小电机)的指针，在 70° 到 110° 之间摆，张力越高角度越大。两样都跟着正在放的这一刻变。",
                  en: "Imitates two things on the board: the four lines of text on a 128\u00d764 screen (OLED), and the pointer of a servo (a small motor that turns to a set angle), swinging between 70\u00b0 and 110\u00b0, further with more tension. Both follow the moment that is playing." },
    w_dev_try: { zh: "边放边看指针跟着张力摆。", en: "Watch the pointer follow the tension while it plays." },
    w_prisms_what: { zh: "四个棱镜，每个是一组现成的设置（速度、移调(transpose，整首升高或降低几个半音)、冷暖、鼓点、密度、空间感、环境声）。点一下，它就按这组设置重新编排整首，选中的那个变成蓝色。",
                     en: "Four prisms, each a ready-made set of settings (speed, transpose, warmth, percussion, density, space, ambience). A click re-arranges the whole piece with that set; the chosen one turns blue." },
    w_prisms_try: { zh: "四个依次点一遍，留意左上角的速度和调怎么变。", en: "Click all four in turn and watch how the tempo and key at the top left change." },
    w_pad_what: { zh: "一块二维的板：左右是冷暖，越往右越暖，伴奏也从分解和弦(broken chord，把和弦的音一个一个弹)换成电钢琴、再换成长音铺底；上下是从安静到忙碌，越往上音越密、鼓越多、稍微快一点。",
                  en: "A two-way pad: left to right is cold to warm, and the accompaniment moves from broken chords to electric piano to long held chords; bottom to top is calm to busy, with more notes, more drums and a slightly quicker tempo." },
    w_pad_how: { zh: "拖动圆点，停下约半秒后它重新编排；点一下板子后也可以用方向键移动圆点。", en: "Drag the dot; about half a second after you stop, it re-arranges. After clicking the pad, the arrow keys move the dot too." },
    w_pad_try: { zh: "把圆点拖到右下角（暖、安静），再拖到左上角（冷、忙碌）。", en: "Drag the dot to the bottom right (warm, calm), then to the top left (cold, busy)." },
    w_fine_what: { zh: "点开后是七个滑块：速度、移调、温暖、鼓点、密度、空间感、环境声，还有环境声种类（无、雨、房间）。拖动后同样会重新编排。",
                   en: "Opens seven sliders: speed, transpose, warmth, percussion, density, space, ambience, plus the ambience type (none, rain, room). Moving one re-arranges the piece too." },
    w_fine_try: { zh: "把「环境声」拉到一半，听雨声。", en: "Pull Ambience to the middle and listen to the rain." },
    w_fb_what: { zh: "听一会儿后按「舒服」或「换个味」。它把你的选择和当时的设置、时段一起记下来，慢慢学你的口味；按「换个味」通常会换一种做法重新编排。",
                 en: "After listening for a while, press Feels good or Change it. It notes your answer together with the settings and the time of day, and slowly learns your taste; Change it usually switches to another way of playing and re-arranges." },
    w_fb_how: { zh: "下面的偏好曲线(preference curve)是每次反馈后它对你口味的把握，越高越合拍；绿点是舒服，红点是换个味。",
                en: "The preference curve below shows how well it has your taste after each answer; higher is closer. Green dots are Feels good, red dots are Change it." },
    w_fb_try: { zh: "隔一会儿按一次，看曲线怎么走。", en: "Answer every so often and watch the curve." },
    w_ab_what: { zh: "按「做对比」，它用同一段旋律做出两个版本：CDR 0.6.1 只在旋律下面加一个三度，Duet 1.0 是完整的编排。做好后用旁边的开关来回切，切换时从同一个位置接着放。",
                 en: "Press Make the comparison and it makes two versions of the same melody: CDR 0.6.1 only adds a third below the tune, Duet 1.0 is the full arrangement. When both are ready, flip the switch next to it; switching keeps your place." },
    w_ab_try: { zh: "在同一句上来回切几次。", en: "Flip back and forth on the same phrase." },
    w_hold_what: { zh: "先在「张力与意外」图上拖出几个小节，再按「延展这一段」。这几个小节会一遍遍循环，每一遍换一点编排，旁边显示是第几小节、第几遍；按「回到整首」从这一段的开头回到整首曲子。",
                   en: "Drag across a few bars on the Tension and surprise chart, then press Hold this. Those bars loop again and again, a little different each pass, with the bars and the pass number shown next to it; Back to the whole piece returns to the full piece from the start of those bars." },
    w_hold_try: { zh: "选四个你喜欢的小节，让它循环几遍。", en: "Pick four bars you like and let them loop a few times." },
    w_notes_h: { zh: "还没做到的地方", en: "Not done yet" },
    w_note_board: { zh: "设备预览只画在页面上。板子的固件还不处理这两类消息，所以真板子上的屏幕和舵机现在不会跟着动。",
                    en: "The device preview is drawn on the page only. The board's firmware does not handle these two kinds of message yet, so the real screen and servo do not move." },
    w_note_mic: { zh: "麦克风录音还没有实际测试过，可能用不了。", en: "Microphone recording has not been tested yet and may not work." },
    w_note_acc: { zh: "和弦认得准不准，目前只在三首内置示例上检查过；换成你自己的歌，可能会认错一些和弦。",
                  en: "How well it recognises chords has only been checked on the three built-in examples; with your own songs it may get some chords wrong." }
  };

  // The welcome panel, in the order the areas appear on screen: header, left column, centre column, right column.
  // `name` lists the page's own label keys (joined by `sep`), so each entry is named exactly as on the page.
  var WELCOME_AREAS = [
    { name: ["w_lang_name"], what: "w_lang_what", tryk: "w_lang_try" },
    { name: ["file"], what: "w_file_what", tryk: "w_file_try" },
    { name: ["demos_h"], what: "w_demos_what", tryk: "w_demos_try" },
    { name: ["mic_h"], what: "w_mic_what", tryk: "w_mic_try" },
    { name: ["keys_h"], what: "w_keys_what", tryk: "w_keys_try" },
    { name: ["kv_061", "kv_v1"], sep: " / ", what: "w_kv_what", tryk: "w_kv_try" },
    { name: ["scene_h"], what: "w_scene_what", how: "w_scene_how", tryk: "w_scene_try" },
    { name: ["play"], what: "w_play_what", tryk: "w_play_try" },
    { name: ["stem_melody", "stem_harmony", "stem_chords", "stem_bass", "stem_source", "stem_air"], sep: " · ", what: "w_stems_what", tryk: "w_stems_try" },
    { name: ["chart_h"], what: "w_chart_what", how: "w_chart_how", tryk: "w_chart_try" },
    { name: ["dev_h"], what: "w_dev_what", tryk: "w_dev_try" },
    { name: ["prisms_h"], what: "w_prisms_what", tryk: "w_prisms_try" },
    { name: ["pad_h"], what: "w_pad_what", how: "w_pad_how", tryk: "w_pad_try" },
    { name: ["fine"], what: "w_fine_what", tryk: "w_fine_try" },
    { name: ["fb_h", "like", "dislike"], head: true, sep: " / ", what: "w_fb_what", how: "w_fb_how", tryk: "w_fb_try" },
    { name: ["ab_h"], what: "w_ab_what", tryk: "w_ab_try" },
    { name: ["hold_h", "hold_btn"], head: true, what: "w_hold_what", tryk: "w_hold_try" }
  ];
  var WELCOME_NOTES = ["w_note_board", "w_note_mic", "w_note_acc"];
  var WELCOME_KEY = "duet.v1.welcome";

  // element id -> dictionary key, for text set on every language switch
  var STATIC = {
    "t-tagline": "tagline", "t-in-h": "in_h", "t-drop": "drop", "file-btn": "file", "t-demos-h": "demos_h",
    "t-mic-h": "mic_h", "t-mic-help": "mic_help", "t-keys-h": "keys_h", "t-keys-help": "keys_help",
    "kv-061": "kv_061", "kv-v1": "kv_v1", "t-scene-h": "scene_h", "t-ro-chord": "ro_chord", "t-ro-key": "ro_key",
    "t-ro-tempo": "ro_tempo", "t-ro-time": "ro_time", "t-scene-help": "scene_help", "t-stems-help": "stems_help",
    "stem-melody": "stem_melody", "stem-harmony": "stem_harmony", "stem-chords": "stem_chords", "stem-bass": "stem_bass",
    "stem-source": "stem_source", "stem-air": "stem_air", "t-now-h": "now_h", "t-prisms-h": "prisms_h",
    "t-pad-h": "pad_h", "t-pad-x": "pad_x", "t-pad-x0": "pad_x0", "t-pad-x1": "pad_x1", "t-pad-y": "pad_y",
    "t-pad-y0": "pad_y0", "t-pad-y1": "pad_y1", "t-pad-help": "pad_help", "t-fine": "fine",
    "t-sl-tempo": "sl_tempo", "t-sl-transpose": "sl_transpose", "t-sl-warmth": "sl_warmth", "t-sl-perc": "sl_perc",
    "t-sl-density": "sl_density", "t-sl-space": "sl_space", "t-sl-air": "sl_air", "t-sel-airkind": "sel_airkind",
    "opt-air-none": "air_none", "opt-air-rain": "air_rain", "opt-air-room": "air_room",
    "t-fb-h": "fb_h", "like-btn": "like", "dislike-btn": "dislike", "t-ab-h": "ab_h", "ab-061": "ab_061",
    "ab-v1": "ab_v1", "t-ab-help": "ab_help", "t-hold-h": "hold_h", "hold-btn": "hold_btn", "hold-stop": "hold_stop",
    "t-hold-help": "hold_help", "t-chart-h": "chart_h", "t-leg-t": "leg_t", "t-leg-s": "leg_s", "t-dev-h": "dev_h",
    "guide-btn": "guide_btn", "welcome-title": "w_title", "welcome-close": "w_close"
  };
  var ARIA = {
    "lang-group": "lang_group", "kv-group": "kv_group", "keys-canvas": "keys_canvas", "scene-canvas": "scene_canvas",
    "stems-group": "stems_group", "pad-canvas": "pad_canvas", "curve-canvas": "curve_canvas", "ab-group": "ab_group",
    "chart-canvas": "chart_canvas", "oled-canvas": "oled_canvas", "servo-canvas": "servo_canvas"
  };

  // ------------------------------------------------------------ pure helpers (exported for tests)
  function clamp(v, lo, hi) { v = Number(v); if (!isFinite(v)) v = lo; return v < lo ? lo : v > hi ? hi : v; }
  function lerp(a, b, u) { return a + (b - a) * u; }
  var RANGES = { tempo: [0.6, 1.4, 1.0], transpose: [-12, 12, 0], warmth: [0, 1, 0.5], perc: [0, 1, 1.0],
                 density: [0, 1, 0.5], space: [0, 1, 0.3], air: [0, 1, 0.0], source_level: [0, 1, 0.6] };
  var TEXTURES = ["block", "arp", "epiano", "pad", "sparse"];
  var AIR_KINDS = ["none", "rain", "room"];

  // Fill and clamp a Settings object (contract 3.4) on the page side, so nothing out of range is ever sent.
  function clampSettings(d, base) {
    var src = d || {}, b = base || {}, out = {};
    Object.keys(RANGES).forEach(function (k) {
      var r = RANGES[k], v = src[k] !== undefined ? src[k] : b[k] !== undefined ? b[k] : r[2];
      out[k] = clamp(v, r[0], r[1]);
    });
    out.transpose = Math.round(out.transpose);
    var tex = src.texture !== undefined ? src.texture : b.texture;
    out.texture = TEXTURES.indexOf(tex) >= 0 ? tex : "block";
    var ak = src.air_kind !== undefined ? src.air_kind : b.air_kind;
    out.air_kind = AIR_KINDS.indexOf(ak) >= 0 ? ak : "none";
    var vo = src.voice !== undefined ? src.voice : b.voice;
    out.voice = vo === "cdr061" ? "cdr061" : "v1";
    var seed = src.seed !== undefined ? src.seed : b.seed;
    out.seed = Math.round(Number(seed) || 0);
    return out;
  }

  // The feel pad. x: 0 = cold .. 1 = warm (colour temperature); y: 0 = calm .. 1 = busy (cognitive friction).
  // x -> warmth 0.15..0.9 and the chord texture (cold: arp, block; warm: epiano, pad);
  // y -> density 0.1..0.9, percussion 0.1..1.0, tempo 0.8..1.15. Everything else comes from `base`.
  function padToSettings(x, y, base) {
    x = clamp(x, 0, 1); y = clamp(y, 0, 1);
    var s = clampSettings(base || {});
    s.warmth = lerp(0.15, 0.9, x);
    s.texture = x < 0.25 ? "arp" : x < 0.5 ? "block" : x < 0.75 ? "epiano" : "pad";
    s.density = lerp(0.1, 0.9, y);
    s.perc = lerp(0.1, 1.0, y);
    s.tempo = lerp(0.8, 1.15, y);
    return clampSettings(s);
  }
  // Where a Settings object sits on the pad (inverse of the warmth/density part of padToSettings).
  function settingsToPad(s) {
    return { x: clamp((Number(s.warmth) - 0.15) / 0.75, 0, 1), y: clamp((Number(s.density) - 0.1) / 0.8, 0, 1) };
  }
  function settingsEqual(a, b) {
    if (!a || !b) return false;
    var ks = Object.keys(RANGES).concat(["texture", "air_kind", "voice", "seed"]);
    for (var i = 0; i < ks.length; i++) {
      var k = ks[i], x = a[k], y = b[k];
      if (typeof x === "number" && typeof y === "number") { if (Math.abs(x - y) > 1e-6) return false; }
      else if (x !== y) return false;
    }
    return true;
  }
  // Midi number for a computer key, from the session tonic and the octave shift. Base home note sits in 60..71.
  function keyToMidi(key, tonic, octave) {
    var k = String(key || "").toLowerCase();
    if (!(k in KEYMAP)) return null;
    var home = 60 + (((Number(tonic) || 0) % 12) + 12) % 12;
    return home + 12 * (Number(octave) || 0) + KEYMAP[k];
  }
  // Frame for a position inside a render (20 frames per second), clamped to the frames that exist.
  function frameAt(render, pos) {
    if (!render || !render.frames || !render.frames.length) return null;
    var hz = Number(render.frames_hz) || FRAMES_HZ;
    var i = Math.floor(Math.max(0, Number(pos) || 0) * hz);
    if (i >= render.frames.length) i = render.frames.length - 1;
    return render.frames[i];
  }
  // Same musical place in a new render: scale by the duration ratio (tempo change).
  function mapPosition(pos, oldRender, newRender) {
    var od = oldRender && Number(oldRender.duration), nd = newRender && Number(newRender.duration);
    if (!od || !nd || !(pos > 0)) return 0;
    var p = pos * nd / od;
    return p >= nd ? 0 : p;
  }
  function keyName(tonic, mode, transpose) {
    var t = ((Number(tonic) || 0) + (Number(transpose) || 0)) % 12;
    t = (t + 12) % 12;
    if (mode === "minor") return { name: NOTE_NAMES[(t + 9) % 12], minor: true };
    return { name: NOTE_NAMES[t], minor: false };
  }
  // a place inside a held-bars render -> the same place in a whole-piece render
  function loopToFull(pos, loopR, fullR, bar0) {
    var M = (S.skeleton && S.skeleton.M) || 4, bt = (fullR && fullR.beat_times) || [];
    var start = bt.length ? bt[Math.min(bt.length - 1, bar0 * M)] : 0;
    var to = loopR && loopR.settings ? Number(loopR.settings.tempo) || 1 : 1;
    var tn = fullR && fullR.settings ? Number(fullR.settings.tempo) || 1 : 1;
    var p = start + pos * to / tn;
    return p >= (Number(fullR && fullR.duration) || 0) ? 0 : p;
  }
  function fmtTime(s) {
    s = Math.max(0, Math.floor(Number(s) || 0));
    var m = Math.floor(s / 60), r = s % 60;
    return m + ":" + (r < 10 ? "0" : "") + r;
  }

  // ------------------------------------------------------------ environment (replaceable by tests)
  var env = {
    setTimeout: function (f, ms) { return root.setTimeout(f, ms); },
    clearTimeout: function (h) { return root.clearTimeout(h); },
    raf: function (f) { return root.requestAnimationFrame ? root.requestAnimationFrame(f) : root.setTimeout(function () { f(Date.now()); }, 33); },
    now: function () { return Date.now(); },
    search: function () { try { return String((root.location && root.location.search) || ""); } catch (e) { return ""; } }
  };

  // ------------------------------------------------------------ state
  var S = {
    lang: "zh", info: null, online: false,
    session: null, skeleton: null, harmony: null, sourceName: "",
    settings: clampSettings({}), pad: { x: 0.5, y: 0.5 }, prism: null, prisms: [],
    render: null,            // what the audio currently plays
    full: null,              // the last whole-piece render (for leaving Hold / A-B)
    playing: false,
    busy: null, busySince: 0, // what the server is doing for us
    statusKey: "st_connecting", statusArgs: {}, statusTone: "busy",
    history: [], variant: null,
    keys: { id: null, tonic: null, voice: "v1", octave: 0, down: {}, harm: {}, harmOwner: {}, starting: null },
    ab: null,                // {cdr061: Render, v1: Render, which}
    hold: null,              // {bar0, bar1, cycle, pending}
    sel: null,               // chart selection {b0, b1} in bars, b1 exclusive
    chartDrag: null, padDrag: false,
    lastFrameIdx: -1, lastFrame: null,
    rec: null,               // {since}
    failedOnce: {}, selfChecked: {}
  };
  S.loadSeq = 0;           // bumped by every audio.load the page asks for; a slower, older one is ignored
  S.intentGen = 0;         // bumped when Hold or A/B starts: a whole-piece render reply from before is dropped
  var R = { inflight: false, queued: null, timer: null };   // render scheduler

  var api, audio, scene;
  var EL = {}, missing = [];
  function $(id) {
    var e = EL[id];
    if (e) return e;
    if (IDS.indexOf(id) < 0 && missing.indexOf(id) < 0) { missing.push(id); report(new Error("ui: id not declared: " + id), "ui.$"); }
    return STUB;
  }
  var STUB = (function () {
    var noop = function () {};
    var cl = { add: noop, remove: noop, toggle: noop, contains: function () { return false; } };
    return { stub: true, style: {}, dataset: {}, classList: cl, addEventListener: noop, setAttribute: noop,
             removeAttribute: noop, getAttribute: function () { return null; }, getContext: function () { return null; },
             focus: noop, click: noop, textContent: "", value: "", disabled: false, hidden: false, open: false,
             getBoundingClientRect: function () { return { left: 0, top: 0, width: 0, height: 0 }; } };
  })();

  function report(err, where) {
    try {
      if (api && api.fail) api.fail(err, where);
      else if (root.console) root.console.error(where, err);
    } catch (e) { /* the error path must never throw */ }
  }
  function once(where, err) {
    if (S.failedOnce[where]) return;
    S.failedOnce[where] = true;
    report(err, where);
  }
  // wrap an async entry point: errors land in the banner + client log, the status line says so
  function guard(where, fn) {
    return function () {
      var args = arguments;
      try {
        var r = fn.apply(this, args);
        if (r && typeof r.then === "function") r.then(null, function (e) { report(e, where); setStatus("st_error", {}, "error"); });
        return r;
      } catch (e) { report(e, where); setStatus("st_error", {}, "error"); }
    };
  }
  function on(id, ev, fn, where) { $(id).addEventListener(ev, guard(where || (id + "." + ev), fn)); }

  // ------------------------------------------------------------ words
  function t(key, args) {
    var d = DICT[key];
    if (args && args.n === 1 && DICT[key + "_one"]) d = DICT[key + "_one"];
    var s = d ? (d[S.lang] !== undefined ? d[S.lang] : d.zh) : key;
    if (args) Object.keys(args).forEach(function (k) { s = String(s).split("{" + k + "}").join(String(args[k])); });
    return s;
  }
  function txt(obj, base) {   // pick title_zh / title_en style fields
    if (!obj) return "";
    return obj[base + "_" + S.lang] || obj[base + "_zh"] || obj[base + "_en"] || obj[base] || "";
  }
  function applyLang() {
    var doc = root.document;
    if (doc) { doc.title = t("title"); if (doc.documentElement && doc.documentElement.setAttribute) doc.documentElement.setAttribute("lang", S.lang === "en" ? "en" : "zh-CN"); }
    // the error banner and the scene's chord-function legend speak the same language as the page
    try { if (api && api.setLang) api.setLang(S.lang); } catch (e) { /* fine */ }
    try { if (scene && scene.setLang) scene.setLang(S.lang); } catch (e) { once("scene.setLang", e); }
    Object.keys(STATIC).forEach(function (id) { $(id).textContent = t(STATIC[id]); });
    Object.keys(ARIA).forEach(function (id) { $(id).setAttribute("aria-label", t(ARIA[id])); });
    $("lang-zh").setAttribute("aria-pressed", S.lang === "zh" ? "true" : "false");
    $("lang-en").setAttribute("aria-pressed", S.lang === "en" ? "true" : "false");
    fillDemos(); fillPrisms(); showStatus(); showButtons(); showSliders(); showKeysInfo(); showFeedback(); showHold();
    showDevice(S.lastFrame); showReadout(S.lastFrame);
    drawChart(); drawPad(); drawKeys(); drawCurve();
    renderWelcome();
  }
  function setLang(l) {
    S.lang = l === "en" ? "en" : "zh";
    try { if (root.localStorage) root.localStorage.setItem("duet.v1.lang", S.lang); } catch (e) { /* storage may be blocked */ }
    applyLang();
  }

  // ------------------------------------------------------------ status line
  function setStatus(key, args, tone) { S.statusKey = key; S.statusArgs = args || {}; S.statusTone = tone || "idle"; showStatus(); }
  function beginBusy(key) { S.busy = key; S.busySince = env.now(); setStatus(key, { n: 0 }, "busy"); }
  function endBusy(key) { if (S.busy === key) S.busy = null; }
  function readyStatus() {
    if (S.needGesture && S.render) setStatus("st_press_play", {}, "idle");
    else if (S.session) setStatus("st_ready", { name: S.sourceName || "" }, "ready");
    else setStatus(S.online ? "st_idle" : "st_offline", {}, S.online ? "idle" : "error");
  }
  function showStatus() {
    var args = S.statusArgs;
    if (S.busy && S.statusKey === S.busy) args = { n: Math.floor((env.now() - S.busySince) / 1000) };
    if (S.rec && S.statusKey === "st_rec") args = { n: Math.floor((env.now() - S.rec.since) / 1000) };
    var s = t(S.statusKey, args);
    if ($("status-text").textContent !== s) $("status-text").textContent = s;
    $("status").setAttribute("data-state", S.statusTone);
  }

  // ------------------------------------------------------------ buttons and panels
  function setBusyBtn(id, busy) {
    var e = $(id);
    e.disabled = !!busy || e.disabled;
    if (busy) e.setAttribute("aria-busy", "true"); else e.removeAttribute("aria-busy");
  }
  function showButtons() {
    var have = !!S.render, sess = !!S.session, loading = !!S.busy && S.busy !== "st_render";
    $("play-btn").disabled = !have || loading;
    $("play-btn").textContent = S.playing ? t("stop") : t("play");
    $("like-btn").disabled = !sess || !!S.fbBusy;
    $("dislike-btn").disabled = !sess || !!S.fbBusy;
    $("ab-btn").disabled = !sess || S.busy === "st_ab";
    $("ab-btn").textContent = S.ab ? t("ab_redo") : t("ab_btn");
    $("ab-061").disabled = !S.ab; $("ab-v1").disabled = !S.ab;
    $("ab-061").setAttribute("aria-pressed", S.ab && S.ab.which === "cdr061" ? "true" : "false");
    $("ab-v1").setAttribute("aria-pressed", S.ab && S.ab.which === "v1" ? "true" : "false");
    for (var i = 0; i < 3; i++) $("demo-" + i).disabled = !!S.opening;
    $("file-btn").disabled = !!S.opening;
    // while recording the same button stops it: only the permission wait disables it
    $("mic-btn").disabled = !!S.opening || (!!S.micBusy && !S.rec);
    $("mic-btn").textContent = S.micBusy && !S.rec ? t("mic_wait") : S.rec ? t("mic_stop") : t("mic_start");
    $("mic-btn").setAttribute("aria-pressed", S.rec ? "true" : "false");
    for (var p = 0; p < 4; p++) {
      $("prism-" + p).disabled = !!S.prismBusy;
      var pr = S.prisms[p];
      $("prism-" + p).setAttribute("aria-pressed", pr && pr.id === S.prism ? "true" : "false");
    }
    showMix();
    showHold();
  }
  function showMix() {
    var mix = {};
    try { mix = (audio && audio.getMix && audio.getMix()) || {}; } catch (e) { once("audio.getMix", e); }
    STEMS.forEach(function (s) {
      var m = mix[s] || {};
      $("stem-" + s).setAttribute("aria-pressed", m.mute ? "false" : "true");
      $("stem-" + s).setAttribute("data-solo", m.solo ? "true" : "false");
    });
  }

  // ------------------------------------------------------------ info, demos, prisms, device
  function fillDemos() {
    var demos = (S.info && S.info.demos) || [];
    for (var i = 0; i < 3; i++) {
      var d = demos[i], e = $("demo-" + i);
      e.hidden = !d;
      if (d) e.textContent = txt(d, "title") || String(d.id || d);
    }
  }
  // info.prisms may be a list of ids, a list of objects, or v1_state.PRISMS as a dict {id: settings + titles}
  function prismList(ps) {
    if (!ps) return [];
    if (!Array.isArray(ps) && typeof ps === "object") ps = Object.keys(ps).map(function (k) { return Object.assign({ id: k }, ps[k]); });
    return ps.map(function (p) {
      if (typeof p === "string") return { id: p };
      p = Object.assign({}, p || {});
      if (!p.settings && p.tempo !== undefined) p.settings = clampSettings(p);   // flat: the prism is its settings
      return p;
    });
  }
  function fillPrisms() {
    for (var i = 0; i < 4; i++) {
      var p = S.prisms[i];
      $("prism-" + i).hidden = !p;
      if (!p) continue;
      $("prism-" + i + "-t").textContent = txt(p, "title") || txt(p, "name") || (DICT["prism_" + p.id] ? t("prism_" + p.id) : String(p.id));
      $("prism-" + i + "-d").textContent = txt(p, "desc") || txt(p, "description") || "";
    }
  }
  function deviceCaption() {
    var d = S.info && S.info.device;
    if (d && typeof d === "object") {
      var s = d["note_" + S.lang] || d["caption_" + S.lang] || d["text_" + S.lang];
      if (s) return String(s);
      // the server says the board does not react to these yet
      var flags = ["servo", "oled", "servo_supported", "oled_supported", "handles_servo", "handles_oled", "supported", "live"];
      for (var i = 0; i < flags.length; i++) if (d[flags[i]] === false) return t("dev_not_yet");
      if (S.lang === "en" && (d.note || d.message)) return String(d.note || d.message);
      if (d.note_zh || d.note) return t("dev_not_yet");
    } else if (typeof d === "string" && d) {
      return S.lang === "en" ? d : t("dev_not_yet");
    }
    return t("dev_preview");
  }

  var init = guard("ui.init", function () {
    var doc = root.document;
    api = DuetV1.api; audio = DuetV1.audio; scene = DuetV1.scene;
    IDS.forEach(function (id) {
      var e = doc && doc.getElementById ? doc.getElementById(id) : null;
      if (e) EL[id] = e; else missing.push(id);
    });
    if (missing.length) report(new Error("ui: page elements missing: " + missing.join(", ")), "ui.init");
    var q = env.search();
    var m = /[?&]lang=(en|zh)\b/.exec(q);
    var stored = null;
    try { stored = root.localStorage ? root.localStorage.getItem("duet.v1.lang") : null; } catch (e) { stored = null; }
    S.lang = m ? m[1] : stored === "en" ? "en" : "zh";
    S.keys.voice = "v1";

    if (!api) { report(new Error("ui: DuetV1.api missing"), "ui.init"); return; }
    if (!audio) report(new Error("ui: DuetV1.audio missing"), "ui.init");
    if (scene) {
      try { scene.mount($("scene-canvas")); } catch (e) { report(e, "scene.mount"); }
      try { if (scene.onRingClick) scene.onRingClick(guard("scene.ringClick", onRingClick)); } catch (e) { report(e, "scene.onRingClick"); }
    } else report(new Error("ui: DuetV1.scene missing"), "ui.init");
    if (audio && audio.on) {
      audio.on("ended", guard("audio.ended", function () { if (!S.hold) { S.playing = false; S.pausedAt = 0; showButtons(); } }));
      audio.on("swap", guard("audio.swap", onSwap));
    }
    bindAll();
    applyLang();
    // first visit: the guide opens by itself. Storage may be blocked (private mode): then it simply opens each time.
    var seen = false;
    try { seen = !!root.localStorage && root.localStorage.getItem(WELCOME_KEY) === "seen"; } catch (e) { seen = false; }
    if (!seen) openWelcome();
    env.raf(frameLoop);
    // if nothing gets rendered in the first minute, still leave the line (with first_render_ready_ms: null)
    env.setTimeout(function () { if (S.firstRenderMs === undefined) writeSelfCheck("no_render_60s"); }, 60000);
    return loadInfo();
  });

  function loadInfo() {
    setStatus("st_connecting", {}, "busy");
    return api.get("/api/v1/info").then(function (info) {
      S.info = info || {};
      S.online = true;
      S.prisms = prismList(S.info.prisms).slice(0, 4);
      if (S.info.default_settings) S.settings = clampSettings(S.info.default_settings);
      S.pad = settingsToPad(S.settings);
      applyLang();
      readyStatus();
      // the server's current suggestion for this time of day (and what it learned); fine if it is not there
      return api.get("/api/v1/context").then(function (c) {
        if (c && c.settings && !S.session) { S.settings = clampSettings(c.settings, S.settings); S.pad = settingsToPad(S.settings); }
        if (c && c.context && c.context.preset) S.prism = c.context.preset;
        showSliders(); drawPad(); showButtons();
      }, function () { /* optional */ });
    }, function (e) {
      S.online = false;
      report(e, "ui.info");
      setStatus("st_offline", {}, "error");
    });
  }

  // ------------------------------------------------------------ opening a piece
  function opened(resp) {
    if (!resp || !resp.session) throw new Error("open: no session in reply");
    S.session = resp.session; S.skeleton = resp.skeleton || null; S.harmony = resp.harmony || null;
    S.sourceName = S.pendingName || (S.skeleton && S.skeleton.source && S.skeleton.source.name) || "";
    S.pendingName = null;
    S.render = null; S.loopBase = null; S.pausedAt = 0;
    S.ab = null; S.hold = null; S.sel = null; S.full = null; S.lastFrame = null; S.lastFrameIdx = -1;
    S.keys.id = null;     // the key may have changed
    try { if (scene) scene.setData({ skeleton: S.skeleton, harmony: S.harmony, render: null }); } catch (e) { report(e, "scene.setData"); }
    drawChart(); drawKeys(); showKeysInfo(); showReadout(null);
  }
  function stopAudio() {
    try {
      if (audio && audio.isPlaying && audio.isPlaying()) { S.pausedAt = Number(audio.position()) || 0; audio.stop(); }
    } catch (e) { once("audio.stop", e); }
    S.playing = false;
  }
  function openWith(busyKey, request, autoplay) {
    if (S.opening) return Promise.resolve();
    S.opening = true; showButtons();
    stopAudio();
    try { if (audio && audio.setLoop) audio.setLoop(false); } catch (e) { once("audio.setLoop", e); }
    beginBusy(busyKey);
    return request().then(function (resp) {
      endBusy(busyKey);
      opened(resp);
      return renderNow({ autoplay: autoplay });
    }).then(function () {
      S.opening = false; showButtons();
    }, function (e) {
      S.opening = false; endBusy(busyKey); showButtons();
      throw e;
    });
  }
  // audio.play() throws synchronously when there is no context or nothing is loaded
  // After play(): is the AudioContext really running? A context made outside a user gesture (a file dropped as the
  // very first action) stays suspended, so play() "succeeds" in silence. Then stop, keep the place, and ask for Play.
  var RUN_WAIT_MS = 600;
  function confirmRunning(pos) {
    if (!audio || typeof audio.ready !== "function" || audio.ready()) {
      if (S.needGesture) { S.needGesture = false; if (!S.busy) readyStatus(); }
      return Promise.resolve();
    }
    return new Promise(function (resolve) {
      var done = false;
      function settle() {
        if (done) return;
        done = true;
        if (audio.ready()) {
          if (S.needGesture) { S.needGesture = false; if (!S.busy) readyStatus(); }
        } else {
          try { audio.stop(); } catch (e) { once("audio.stop", e); }
          S.playing = false; S.pausedAt = Number(pos) || 0; S.needGesture = true;
          setStatus("st_press_play", {}, "idle");
          showButtons();
        }
        resolve();
      }
      var p = null;
      try { p = audio.ensure(); } catch (e) { p = null; }
      Promise.resolve(p).then(settle, settle);
      env.setTimeout(settle, RUN_WAIT_MS);   // a resume() without a gesture never settles
    });
  }
  function startAt(pos) {
    try { audio.play(pos); S.playing = true; }
    catch (e) {
      S.playing = false;
      return Promise.resolve(audio.ensure()).then(function () { audio.play(pos); S.playing = true; showButtons(); return confirmRunning(pos); });
    }
    return confirmRunning(pos);
  }
  function ensureAudio() {
    // must be called synchronously inside the click / key handler (user gesture)
    try { if (audio && audio.ensure) { var p = audio.ensure(); if (p && p.then) p.then(null, function (e) { once("audio.ensure", e); }); } }
    catch (e) { once("audio.ensure", e); }
  }
  function openDemo(i) {
    ensureAudio();
    var d = ((S.info && S.info.demos) || [])[i];
    if (!d) return;
    S.pendingName = txt(d, "title") || String(d.id);
    return openWith("st_analyse", function () { return api.post("/api/v1/open", { demo: d.id || d }); }, true);
  }
  var MAX_UPLOAD_BYTES = 40 * 1024 * 1024;   // the server's limit (contract 5)
  var AUDIO_EXT = /\.(wav|wave|mp3|flac|m4a|aiff?|ogg|midi?)$/i;   // .mid/.midi: the server reads MIDI as notes
  function openFile(file) {
    ensureAudio();
    if (!file) return;
    if (!AUDIO_EXT.test(file.name || "") && !/^audio\//.test(file.type || "")) { $("in-msg").textContent = t("bad_file"); return; }
    if (Number(file.size) > MAX_UPLOAD_BYTES) {
      $("in-msg").textContent = t("too_big", { mb: Math.round(Number(file.size) / 1048576) });
      return;
    }
    $("in-msg").textContent = "";
    S.pendingName = file.name || "";
    return openWith("st_analyse", function () {
      return file.arrayBuffer().then(function (buf) { return api.upload(file.name || "upload.wav", buf); });
    }, true);
  }

  // ------------------------------------------------------------ rendering (debounced, one request in flight)
  function scheduleRender() {
    if (R.timer !== null) env.clearTimeout(R.timer);
    R.timer = env.setTimeout(function () { R.timer = null; guard("ui.render", requestRender)(); }, RENDER_DEBOUNCE_MS);
  }
  function requestRender(opts) {
    if (!S.session) return Promise.resolve();
    if (S.hold) return Promise.resolve();        // Hold picks up the new settings on its next pass
    var job = { session: S.session, settings: clampSettings(S.settings), opts: opts || {}, gen: S.intentGen };
    if (R.inflight) { R.queued = job; return Promise.resolve(); }   // a newer request replaces a queued one
    return runRender(job);
  }
  function renderNow(opts) {
    if (R.timer !== null) { env.clearTimeout(R.timer); R.timer = null; }
    return requestRender(opts);
  }
  function runRender(job) {
    R.inflight = true;
    S.ab = null;
    beginBusy("st_render"); showButtons();
    return api.post("/api/v1/render", { session: job.session, settings: job.settings }).then(function (r) {
      if (job.session !== S.session || R.queued) return null;   // stale: a newer one is coming
      // Hold or A/B started while this whole-piece render was being made: it must not replace their playback
      if (job.gen !== S.intentGen || S.hold || S.ab) return null;
      return applyRender(r, job.opts.autoplay);
    }).then(function () {
      finishRender();
    }, function (e) {
      finishRender();
      report(e, "ui.render");
      setStatus("st_error", {}, "error");
    });
  }
  function finishRender() {
    R.inflight = false;
    endBusy("st_render");
    if (R.queued) { var q = R.queued; R.queued = null; runRender(q); return; }
    if (!S.busy && S.statusTone !== "error") readyStatus();
    showButtons();
  }
  // Put a new render in the player. If something is playing, continue at the same musical place.
  function applyRender(r, autoplay, keepPos) {
    if (!r || !r.render_id) throw new Error("render: empty reply");
    var old = S.render, wasPlaying = S.playing, t0 = env.now(), pos0 = 0;
    // paused: the place to keep is where Play would resume
    try { pos0 = wasPlaying && audio && audio.position ? Number(audio.position()) || 0 : (Number(S.pausedAt) || 0); } catch (e) { pos0 = 0; }
    var my = ++S.loadSeq;
    var p = audio && audio.load ? audio.load(r) : Promise.resolve();
    return Promise.resolve(p).then(function () {
      if (my !== S.loadSeq) return;           // a newer load started meanwhile: the audio is not playing this one
      var posOld = pos0 + (wasPlaying ? (env.now() - t0) / 1000 : 0);
      if (old && old.duration && posOld >= old.duration) posOld = posOld % old.duration;
      var pos;
      if (keepPos) pos = Math.min(posOld, Math.max(0, (Number(r.duration) || 0) - 0.05));
      else if (S.loopBase && old && old === S.loopBase.render) pos = loopToFull(posOld, old, r, S.loopBase.bar0);
      else pos = mapPosition(posOld, old, r);
      S.loopBase = null;
      S.render = r;
      if (!S.ab && !S.hold) S.full = r;
      S.lastFrameIdx = -1;
      try { if (scene) scene.setData({ skeleton: S.skeleton, harmony: S.harmony, render: r }); } catch (e) { report(e, "scene.setData"); }
      try { if (scene) scene.setMix(audio.getMix()); } catch (e) { once("scene.setMix", e); }
      liveFromSettings();     // the render has warmth/space baked in: the live layer goes back to the difference (0)
      showButtons();
      firstRenderReady();
      if (wasPlaying) { S.pausedAt = 0; return startAt(pos); }      // load() already stopped the old one
      if (autoplay) { S.pausedAt = 0; return startAt(0); }
      S.playing = false;
      S.pausedAt = pos;                         // Play resumes at the same musical place in the new render
    });
  }

  // ------------------------------------------------------------ play / stop
  function togglePlay() {
    ensureAudio();
    if (!S.render) return;
    if (S.playing) {
      var here = 0;
      try { here = Number(audio.position()) || 0; } catch (e) { here = 0; }
      audio.stop(); S.playing = false; S.pausedAt = here;
      showButtons();
      return;
    }
    var pos = Number(S.pausedAt) || 0;
    if (S.render.duration && pos >= S.render.duration - 0.05) pos = 0;
    return startAt(pos).then(function () {
      showButtons();
      // Stop dropped the queued pass of Infinite Hold: ask for the next one again, or the variations stop
      if (S.hold && S.playing) return queueCycle(S.hold);
    }, function (e) { showButtons(); throw e; });
  }

  // ------------------------------------------------------------ prisms, pad, sliders
  function choosePrism(i) {
    ensureAudio();
    var p = S.prisms[i];
    if (!p) return;
    S.prism = p.id;
    var get = p.settings ? Promise.resolve({ settings: p.settings })
                         : api.post("/api/v1/context", { context: currentContext() });
    S.prismBusy = true; setBusyBtn("prism-" + i, true); showButtons();
    return get.then(function (c) {
      S.prismBusy = false; $("prism-" + i).removeAttribute("aria-busy");
      if (c && c.settings) S.settings = clampSettings(c.settings, S.settings);
      S.pad = settingsToPad(S.settings);
      liveFromSettings(); showSliders(); drawPad(); showButtons();
      exitHoldQuiet();
      return renderNow();
    }, function (e) { S.prismBusy = false; $("prism-" + i).removeAttribute("aria-busy"); showButtons(); throw e; });
  }
  function currentContext() {
    var h = new Date(env.now()).getHours();
    var tod = h >= 5 && h < 11 ? "morning" : h < 17 && h >= 11 ? "day" : h >= 17 && h < 22 ? "evening" : "night";
    return { time_of_day: tod, preset: S.prism || null };
  }
  function liveFromSettings() {
    // setLive stacks on top of the render, which already has its own warmth/space baked in: send only the extra
    var baked = (S.render && S.render.settings) || null;
    var lw = baked ? Math.max(0, S.settings.warmth - (Number(baked.warmth) || 0)) : 0;
    var ls = baked ? Math.max(0, S.settings.space - (Number(baked.space) || 0)) : 0;
    try { if (audio && audio.setLive) audio.setLive({ warmth: lw, space: ls }); } catch (e) { once("audio.setLive", e); }
    try { if (scene && scene.setStyle) scene.setStyle({ warmth: S.settings.warmth, friction: S.pad.y }); } catch (e) { once("scene.setStyle", e); }
  }
  function padMoved(x, y) {
    S.pad = { x: clamp(x, 0, 1), y: clamp(y, 0, 1) };
    S.settings = padToSettings(S.pad.x, S.pad.y, S.settings);
    S.prism = null;
    liveFromSettings(); showSliders(); drawPad(); showButtons();
    scheduleRender();
  }
  function padEventXY(ev) {
    var c = $("pad-canvas"), r = c.getBoundingClientRect();
    var w = r.width || c.width || 1, h = r.height || c.height || 1;
    return { x: (ev.clientX - r.left) / w, y: 1 - (ev.clientY - r.top) / h };
  }
  var SLIDERS = ["tempo", "transpose", "warmth", "perc", "density", "space", "air"];
  function showSliders() {
    var s = S.settings;
    SLIDERS.forEach(function (k) { $("sl-" + k).value = String(s[k]); });
    $("sel-airkind").value = s.air_kind;
    $("out-tempo").textContent = "×" + s.tempo.toFixed(2);
    $("out-transpose").textContent = t("semi", { n: (s.transpose > 0 ? "+" : "") + s.transpose });
    ["warmth", "perc", "density", "space", "air"].forEach(function (k) { $("out-" + k).textContent = String(Math.round(s[k] * 100)); });
  }
  function sliderMoved(k) {
    var v = Number($("sl-" + k).value);
    var d = {}; d[k] = v;
    if (k === "air" && v > 0 && S.settings.air_kind === "none") d.air_kind = "rain";   // ambience needs a kind to be heard
    S.settings = clampSettings(d, S.settings);
    S.pad = settingsToPad(S.settings);
    S.prism = null;
    liveFromSettings(); showSliders(); drawPad(); showButtons();
    scheduleRender();
  }

  // ------------------------------------------------------------ feedback
  function sendFeedback(verdict) {
    ensureAudio();
    if (!S.session || S.fbBusy) return;
    S.fbBusy = true;
    setBusyBtn(verdict === "like" ? "like-btn" : "dislike-btn", true); showButtons();
    var sent = clampSettings(S.settings);
    return api.post("/api/v1/feedback", { session: S.session, verdict: verdict, context: currentContext(), settings: sent })
      .then(function (resp) {
        S.fbBusy = false; $("like-btn").removeAttribute("aria-busy"); $("dislike-btn").removeAttribute("aria-busy");
        resp = resp || {};
        if (resp.history) S.history = resp.history.slice();
        S.variant = resp.variant !== undefined ? resp.variant : null;
        showFeedback(); drawCurve(); showButtons();
        if (resp.settings) {
          var next = clampSettings(resp.settings, S.settings);
          if (!settingsEqual(next, S.settings)) {
            S.settings = next; S.pad = settingsToPad(next); S.prism = null;
            liveFromSettings(); showSliders(); drawPad();
            exitHoldQuiet();
            return renderNow();
          }
        }
      }, function (e) {
        S.fbBusy = false; $("like-btn").removeAttribute("aria-busy"); $("dislike-btn").removeAttribute("aria-busy"); showButtons();
        throw e;
      });
  }
  function showFeedback() {
    var n = S.history.length;
    var s = n ? t("fb_count", { n: n }) : t("fb_empty");
    if (n && S.variant !== null && S.variant !== undefined && S.history[n - 1] && S.history[n - 1].verdict === "dislike") s += " " + t("fb_variant", { n: S.variant });
    $("fb-note").textContent = s;
  }

  // ------------------------------------------------------------ A/B: CDR 0.6.1 vs Duet 1.0
  function makeAB() {
    ensureAudio();
    if (!S.session) return;
    exitHoldQuiet();
    S.intentGen++;
    beginBusy("st_ab"); setBusyBtn("ab-btn", true); showButtons();
    var settings = clampSettings(S.settings);
    return api.post("/api/v1/ab", { session: S.session, settings: settings }).then(function (resp) {
      $("ab-btn").removeAttribute("aria-busy");
      if (!resp || !resp.cdr061 || !resp.v1) throw new Error("ab: incomplete reply");
      endBusy("st_ab");
      S.ab = { cdr061: resp.cdr061, v1: resp.v1, which: "cdr061" };
      return applyRender(resp.cdr061, !S.playing, true).then(function () { S.ab.which = "cdr061"; readyStatus(); showButtons(); });
    }, function (e) { endBusy("st_ab"); $("ab-btn").removeAttribute("aria-busy"); showButtons(); throw e; });
  }
  function switchAB(which) {
    ensureAudio();
    if (!S.ab || S.ab.which === which || S.abBusy) return;
    var ab = S.ab, r = ab[which];
    S.abBusy = true;
    return applyRender(r, false, true).then(function () { S.abBusy = false; if (S.ab === ab) ab.which = which; showButtons(); },
                                           function (e) { S.abBusy = false; throw e; });
  }

  // ------------------------------------------------------------ Infinite Hold
  function holdStart() {
    ensureAudio();
    if (!S.session || !S.sel || S.hold) return;
    S.ab = null;
    S.intentGen++;
    var h = S.hold = { bar0: S.sel.b0, bar1: S.sel.b1, cycle: 0, pending: false };
    beginBusy("st_hold"); setBusyBtn("hold-btn", true); showHold();
    return api.post("/api/v1/render", { session: S.session, settings: clampSettings(S.settings), loop: { bar0: h.bar0, bar1: h.bar1 }, cycle: 0 })
      .then(function (r) {
        endBusy("st_hold"); $("hold-btn").removeAttribute("aria-busy");
        if (S.hold !== h) return;
        if (!r || !r.render_id) throw new Error("hold: empty reply");
        var my = ++S.loadSeq;
        return Promise.resolve(audio.load(r)).then(function () {
          if (S.hold !== h || my !== S.loadSeq) return;
          S.render = r; S.lastFrameIdx = -1; S.loopBase = { render: r, bar0: h.bar0 };
          try { scene.setData({ skeleton: S.skeleton, harmony: S.harmony, render: r }); } catch (e) { report(e, "scene.setData"); }
          audio.setLoop(true);
          liveFromSettings();
          return startAt(0).then(function () { readyStatus(); showButtons(); return queueCycle(h); });
        });
      }, function (e) { endBusy("st_hold"); $("hold-btn").removeAttribute("aria-busy"); S.hold = null; showButtons(); throw e; });
  }
  function queueCycle(h) {
    if (S.hold !== h || h.pending) return Promise.resolve();
    h.pending = true;
    var cycle = h.cycle + 1;
    return api.post("/api/v1/render", { session: S.session, settings: clampSettings(S.settings), loop: { bar0: h.bar0, bar1: h.bar1 }, cycle: cycle })
      .then(function (r) {
        if (S.hold !== h) return;
        return Promise.resolve(audio.queueNext(r)).then(function () { h.pending = false; h.queuedCycle = cycle; });
      }).then(null, function (e) { h.pending = false; throw e; });
  }
  function onSwap(r) {
    if (!S.hold || !r) return;
    var h = S.hold;
    S.render = r; S.lastFrameIdx = -1; S.loopBase = { render: r, bar0: h.bar0 };
    h.cycle = h.queuedCycle || h.cycle + 1;
    try { scene.setData({ skeleton: S.skeleton, harmony: S.harmony, render: r }); } catch (e) { report(e, "scene.setData"); }
    showHold();
    return queueCycle(h);
  }
  function exitHoldQuiet() {
    if (!S.hold) return false;
    S.hold = null;
    try { audio.setLoop(false); } catch (e) { once("audio.setLoop", e); }
    showHold();
    return true;
  }
  function holdStop() {
    ensureAudio();
    var h = S.hold;
    if (!h) return;
    exitHoldQuiet();
    var full = S.full, wasPlaying = S.playing;
    if (!full) return renderNow();
    // back to the whole piece, starting where the held bars begin
    var my = ++S.loadSeq;
    return Promise.resolve(audio.load(full)).then(function () {
      if (my !== S.loadSeq) return;
      S.render = full; S.lastFrameIdx = -1; S.loopBase = null;
      try { scene.setData({ skeleton: S.skeleton, harmony: S.harmony, render: full }); } catch (e) { report(e, "scene.setData"); }
      var M = (S.skeleton && S.skeleton.M) || 4, bt = full.beat_times || [];
      var start = bt[Math.min(bt.length - 1, h.bar0 * M)] || 0;
      liveFromSettings();
      var go = wasPlaying ? startAt(start) : Promise.resolve();
      if (!wasPlaying) { S.playing = false; S.pausedAt = start; }
      showButtons();
      return go.then(function () { if (!settingsEqual(full.settings, S.settings)) return renderNow(); });
    });
  }
  function showHold() {
    var sel = S.sel, h = S.hold;
    var s = "";
    if (h) s = t("hold_range", { a: h.bar0 + 1, b: h.bar1 }) + t("hold_pass", { n: h.cycle + 1 });
    else if (sel) s = t("hold_range", { a: sel.b0 + 1, b: sel.b1 });
    $("hold-range").textContent = s;
    $("hold-btn").hidden = !!h;
    $("hold-stop").hidden = !h;
    $("hold-btn").disabled = !S.session || !sel || S.busy === "st_hold";
  }

  // ------------------------------------------------------------ stems (mute / solo)
  function toggleStem(stem, solo) {
    if (!audio) return;
    var mix = audio.getMix() || {};
    if (solo) {
      var cur = null;
      STEMS.forEach(function (s) { if (mix[s] && mix[s].solo) cur = s; });
      audio.setSolo(cur === stem ? null : stem);
    } else {
      audio.setMute(stem, !(mix[stem] && mix[stem].mute));
    }
  }
  // the scene passes the ring's stems: harmony ring = harmony + chords, halo = source + air
  function onRingClick(stem, opts) {
    var solo = !!(opts && opts.solo);
    var group = (opts && opts.stems && opts.stems.length) ? opts.stems.filter(function (s) { return STEMS.indexOf(s) >= 0; })
              : stem === "halo" ? ["source", "air"] : [stem];
    if (!group.length) return;
    if (solo && group.length === 1) toggleStem(group[0], true);
    else if (solo) {
      // audio.setSolo takes one stem; a ring of several stems is soloed by muting every other stem
      var mx = audio.getMix() || {};
      var already = STEMS.every(function (s) { return group.indexOf(s) >= 0 ? !(mx[s] && mx[s].mute) : !!(mx[s] && mx[s].mute); });
      audio.setSolo(null);
      STEMS.forEach(function (s) { audio.setMute(s, already ? false : group.indexOf(s) < 0); });
    } else {
      var mix = audio.getMix() || {};
      var mute = !(mix[group[0]] && mix[group[0]].mute);
      group.forEach(function (s) { audio.setMute(s, mute); });
    }
    try { scene.setMix(audio.getMix()); } catch (e) { once("scene.setMix", e); }
    showMix();
  }
  function stemClick(stem, ev) {
    toggleStem(stem, !!(ev && (ev.altKey || ev.shiftKey)));
    try { if (scene) scene.setMix(audio.getMix()); } catch (e) { once("scene.setMix", e); }
    showMix();
  }

  // ------------------------------------------------------------ microphone
  function micClick() {
    ensureAudio();
    if (S.micBusy && !S.rec) return;
    if (!S.rec) {
      stopAudio();      // echo cancellation is off: whatever plays now would be in the recording
      S.micBusy = true; showButtons();
      return Promise.resolve(audio.recordStart()).then(function () {
        S.rec = { since: env.now() };
        setStatus("st_rec", {}, "busy");
        $("in-msg").textContent = "";
        showButtons();
      }, function (e) {
        S.micBusy = false; S.rec = null; showButtons();
        $("in-msg").textContent = t("mic_denied");
        report(e, "ui.mic");
        readyStatus();
      });
    }
    return micStop();
  }
  function micStop() {
    if (!S.rec) return;
    S.rec = null; S.micBusy = false;
    $("mic-time").textContent = "";
    showButtons();
    S.pendingName = t("mic_name");
    return openWith("st_analyse", function () {
      return Promise.resolve(audio.recordStop()).then(function (res) {
        if (!res || !res.bytes) throw new Error("mic: no audio");
        return api.upload(res.name || "recording.wav", res.bytes);
      });
    }, true);
  }

  // ------------------------------------------------------------ computer keys
  function ensureKeys() {
    var tonic = S.skeleton ? (Number(S.skeleton.tonic) || 0) : 0;
    var voice = S.keys.voice;
    if (S.keys.id && S.keys.tonic === tonic && S.keys.vvoice === voice) return Promise.resolve(S.keys.id);
    if (S.keys.starting && S.keys.startTonic === tonic && S.keys.startVoice === voice) return S.keys.starting;
    S.keys.startTonic = tonic; S.keys.startVoice = voice;
    var p = S.keys.starting = api.post("/api/v1/keys/start", { tonic: tonic, voice: voice }).then(function (r) {
      if (S.keys.starting === p) S.keys.starting = null;
      if (!r || !r.keys) throw new Error("keys/start: no id");
      S.keys.id = r.keys; S.keys.tonic = tonic; S.keys.vvoice = voice;
      return r.keys;
    }, function (e) { if (S.keys.starting === p) S.keys.starting = null; throw e; });
    return p;
  }
  function isTyping(target) {
    if (!target) return false;
    var tag = String(target.tagName || "").toUpperCase();
    if (tag === "TEXTAREA" || tag === "SELECT") return true;
    if (tag === "INPUT") return !/^(range|button|checkbox|radio|file|submit|reset|color)$/i.test(String(target.type || "text"));
    return !!target.isContentEditable;
  }
  function noteOn(midi) {
    var voice = S.keys.voice;
    // the pressed note may be sounding as another key's harmony: release it there first
    var owner = S.keys.harmOwner[midi];
    if (owner !== undefined) {
      delete S.keys.harmOwner[midi];
      S.keys.harm[owner] = (S.keys.harm[owner] || []).filter(function (h) { return h !== midi; });
      try { audio.keyUp(midi); } catch (e) { once("audio.keyUp", e); }
    }
    var token = S.keys.token = (S.keys.token || 0) + 1;
    S.keys.down[midi] = token;
    audio.keyDown(midi, [], voice);            // the key's own note at once
    try { scene.pulse("melody", midi, 0.9); } catch (e) { once("scene.pulse", e); }
    drawKeys();
    var t0 = env.now() / 1000;
    return ensureKeys().then(function (id) {
      return api.post("/api/v1/keys/note", { keys: id, midi: midi, t: t0 });
    }).then(function (resp) {
      if (!resp || S.keys.down[midi] !== token) return;  // released (or pressed again) before the answer
      // audio.keyDown ignores a second call on a held midi (auto-repeat guard), so each harmony note is started as
      // its own voice and released together with the key that asked for it
      var harm = (resp.harmony || []).map(Number).filter(function (h) {
        return h >= 0 && h <= 127 && h !== midi && !S.keys.down[h] && !S.keys.harmOwner[h];
      });
      S.keys.harm[midi] = harm;
      harm.forEach(function (h) {
        S.keys.harmOwner[h] = midi;
        audio.keyDown(h, [], voice);
        try { scene.pulse("harmony", h, 0.7); } catch (e) { once("scene.pulse", e); }
      });
      if (resp.chord) { S.keysChord = resp.chord; $("ro-chord").textContent = chordLabel(resp.chord); }
    });
  }
  function noteOff(midi) {
    if (!S.keys.down[midi]) return;
    delete S.keys.down[midi];
    try { audio.keyUp(midi); } catch (e) { once("audio.keyUp", e); }
    (S.keys.harm[midi] || []).forEach(function (h) {
      delete S.keys.harmOwner[h];
      try { audio.keyUp(h); } catch (e) { once("audio.keyUp", e); }
    });
    delete S.keys.harm[midi];
    drawKeys();
  }
  function allNotesOff() {
    Object.keys(S.keys.down).forEach(function (m) { noteOff(Number(m)); });
    // a harmony answer that arrived for a key released meanwhile is dropped in noteOn; nothing else can hang
    S.keys.byKey = {};
  }
  function keyIdentity(ev) {
    // the physical key (ev.code) first, so the layout of A..K stays put on AZERTY / QWERTZ / non-Latin layouts
    if (ev.code && /^Key[A-Z]$/.test(ev.code)) return ev.code.slice(3).toLowerCase();
    return String(ev.key || "").toLowerCase();
  }
  function onKeyDown(ev) {
    if (!ev) return;
    // while the guide is open the music keys are off; Esc closes it
    if (S.welcomeOpen) {
      if ((ev.key === "Escape" || ev.key === "Esc") && !ev.repeat) { closeWelcome(); if (ev.preventDefault) ev.preventDefault(); }
      return;
    }
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    if (isTyping(ev.target)) return;
    var k = keyIdentity(ev);
    if (k === "z" || k === "x") {
      if (ev.repeat) return;
      allNotesOff();
      S.keys.octave = clamp(S.keys.octave + (k === "z" ? -1 : 1), -2, 2);
      showKeysInfo(); drawKeys();
      if (ev.preventDefault) ev.preventDefault();
      return;
    }
    if (!(k in KEYMAP)) return;
    if (ev.preventDefault) ev.preventDefault();
    if (ev.repeat) return;
    ensureAudio();
    var midi = keyToMidi(k, S.skeleton ? S.skeleton.tonic : 0, S.keys.octave);
    if (S.keys.down[midi]) return;
    S.keys.byKey = S.keys.byKey || {};
    S.keys.byKey[k] = midi;
    return noteOn(midi);
  }
  function onKeyUp(ev) {
    var k = keyIdentity(ev);
    var midi = S.keys.byKey && S.keys.byKey[k];
    if (midi === undefined || midi === null) return;
    delete S.keys.byKey[k];
    noteOff(midi);
  }
  function setKeyVoice(v) {
    ensureAudio();
    allNotesOff();
    S.keys.voice = v === "cdr061" ? "cdr061" : "v1";
    showKeysInfo();
    return ensureKeys();
  }
  function showKeysInfo() {
    $("keys-oct").textContent = t("keys_oct", { n: (S.keys.octave > 0 ? "+" : "") + S.keys.octave });
    $("kv-061").setAttribute("aria-pressed", S.keys.voice === "cdr061" ? "true" : "false");
    $("kv-v1").setAttribute("aria-pressed", S.keys.voice === "v1" ? "true" : "false");
  }
  // ------------------------------------------------------------ welcome panel (使用说明 / Guide)
  // Opening and closing never touch the sound: the page-wide first-gesture listener (capture phase) already turns
  // the sound context on for any click or key, and the "press Play" hint only depends on playback.
  function areaName(a) {
    var parts = a.name.map(function (k) { return t(k); }), sep = a.sep || " / ";
    if (a.head) return parts[0] + (S.lang === "en" ? ": " : "：") + parts.slice(1).join(sep);
    return parts.join(sep);
  }
  function demoTitle(id, fallbackKey) {
    var ds = (S.info && S.info.demos) || [];
    for (var i = 0; i < ds.length; i++) if (ds[i] && ds[i].id === id) return txt(ds[i], "title") || String(id);
    return t(fallbackKey);
  }
  function prismTitle(id) {
    for (var i = 0; i < S.prisms.length; i++) {
      var p = S.prisms[i];
      if (p && p.id === id) return txt(p, "title") || txt(p, "name") || (DICT["prism_" + id] ? t("prism_" + id) : String(id));
    }
    return DICT["prism_" + id] ? t("prism_" + id) : String(id);
  }
  // Everything the panel says, in the current language (also what the tests read).
  function welcomeModel() {
    return {
      title: t("w_title"), close: t("w_close"), intro: t("w_intro"),
      startH: t("w_start_h"),
      steps: [t("w_step1", { demo: demoTitle("pop", "w_demo_pop") }),
              t("w_step2", { a: prismTitle("rainy"), b: prismTitle("night") }),
              t("w_step3")],
      areasH: t("w_areas_h"), tryLabel: t("w_try"),
      areas: WELCOME_AREAS.map(function (a) {
        return { name: areaName(a), what: t(a.what), how: a.how ? t(a.how) : "", tryText: t(a.tryk) };
      }),
      notesH: t("w_notes_h"),
      notes: WELCOME_NOTES.map(function (k) { return t(k); })
    };
  }
  function renderWelcome() {
    var box = $("welcome-body"), doc = root.document;
    if (box.stub || !doc || !doc.createElement) return;
    var M = welcomeModel();
    if (box.replaceChildren) box.replaceChildren(); else box.textContent = "";
    function add(parent, tag, cls, text) {
      var e = doc.createElement(tag);
      if (cls) e.className = cls;
      if (text !== undefined) e.textContent = text;
      parent.appendChild(e);
      return e;
    }
    add(box, "p", "w-intro", M.intro);
    add(box, "h3", "w-h", M.startH);
    var ol = add(box, "ol", "w-steps");
    M.steps.forEach(function (s) { add(ol, "li", "", s); });
    add(box, "h3", "w-h", M.areasH);
    M.areas.forEach(function (a) {
      var sec = add(box, "section", "w-area");
      add(sec, "h4", "w-name", a.name);
      add(sec, "p", "w-what", a.what);
      if (a.how) add(sec, "p", "w-what", a.how);
      var tr = add(sec, "p", "w-try");
      add(tr, "b", "", M.tryLabel);
      add(tr, "span", "", a.tryText);
    });
    add(box, "h3", "w-h", M.notesH);
    var ul = add(box, "ul", "w-notes");
    M.notes.forEach(function (s) { add(ul, "li", "", s); });
  }
  function setInert(on) {
    ["top", "main-grid"].forEach(function (id) {
      var e = $(id);
      if (on) { e.setAttribute("inert", ""); e.inert = true; } else { e.removeAttribute("inert"); e.inert = false; }
    });
  }
  function openWelcome() {
    if (S.welcomeOpen) return;
    S.welcomeOpen = true;
    allNotesOff();             // a key held while the guide opens must not keep sounding
    renderWelcome();
    $("welcome").hidden = false;
    setInert(true);
    try { $("welcome-panel").focus(); } catch (e) { /* fine */ }
  }
  function closeWelcome() {
    if (!S.welcomeOpen) return;
    S.welcomeOpen = false;
    $("welcome").hidden = true;
    setInert(false);
    try { if (root.localStorage) root.localStorage.setItem(WELCOME_KEY, "seen"); } catch (e) { /* storage may be blocked */ }
    try { $("guide-btn").focus(); } catch (e) { /* fine */ }
  }

  // keyboard drawing geometry: two octaves of white keys from the C at or below the home note
  var WHITE_PCS = [0, 2, 4, 5, 7, 9, 11];
  function keysLayout(w, h) {
    var tonic = S.skeleton ? ((Number(S.skeleton.tonic) || 0) % 12 + 12) % 12 : 0;
    var low = 60 + 12 * S.keys.octave;        // C of the home octave
    var whites = [], blacks = [];
    for (var m = low; m < low + 24 + 1; m++) {
      var pc = m % 12;
      if (WHITE_PCS.indexOf(pc) >= 0) whites.push(m);
    }
    var ww = w / whites.length;
    var xs = {};
    whites.forEach(function (m, i) { xs[m] = { x: i * ww, w: ww, black: false }; });
    for (var b = low; b < low + 24; b++) {
      if (WHITE_PCS.indexOf(b % 12) < 0 && xs[b - 1]) { xs[b] = { x: xs[b - 1].x + ww * 0.65, w: ww * 0.7, black: true }; blacks.push(b); }
    }
    var labels = {};
    Object.keys(KEYMAP).forEach(function (k) { labels[keyToMidi(k, tonic, S.keys.octave)] = k.toUpperCase(); });
    return { whites: whites, blacks: blacks, xs: xs, labels: labels, ww: ww, h: h, tonicPc: tonic };
  }
  function drawKeys() {
    var c = $("keys-canvas"), g = ctx2d(c);
    if (!g) return;
    fit(c);
    var w = c.width, h = c.height, L = keysLayout(w, h);
    g.clearRect(0, 0, w, h);
    L.whites.forEach(function (m) {
      var k = L.xs[m], down = !!S.keys.down[m];
      g.fillStyle = down ? COL.accent : (m % 12 === L.tonicPc ? COL.accentSoft : COL.white);
      g.fillRect(k.x + 1, 0, k.w - 2, h - 2);
      if (L.labels[m]) {
        g.fillStyle = down ? COL.accentInk : COL.ink; g.font = "600 " + Math.round(h * 0.17) + "px ui-monospace, Menlo, monospace";
        g.textAlign = "center"; g.textBaseline = "alphabetic";
        g.fillText(L.labels[m], k.x + k.w / 2, h - h * 0.1);
      }
    });
    L.blacks.forEach(function (m) {
      var k = L.xs[m], down = !!S.keys.down[m];
      g.fillStyle = down ? COL.accent : COL.ink;
      g.fillRect(k.x, 0, k.w, h * 0.6);
      if (L.labels[m]) {
        g.fillStyle = COL.white; g.font = "600 " + Math.round(h * 0.14) + "px ui-monospace, Menlo, monospace";
        g.textAlign = "center"; g.textBaseline = "alphabetic";
        g.fillText(L.labels[m], k.x + k.w / 2, h * 0.52);
      }
    });
  }
  function keysPointer(ev) {
    var c = $("keys-canvas"), r = c.getBoundingClientRect();
    var sx = c.width / (r.width || c.width || 1), sy = c.height / (r.height || c.height || 1);
    var x = (ev.clientX - r.left) * sx, y = (ev.clientY - r.top) * sy, L = keysLayout(c.width, c.height);
    var hit = null;
    if (y < c.height * 0.6) L.blacks.forEach(function (m) { var k = L.xs[m]; if (x >= k.x && x < k.x + k.w) hit = m; });
    if (hit === null) L.whites.forEach(function (m) { var k = L.xs[m]; if (x >= k.x && x < k.x + k.w) hit = m; });
    return hit;
  }

  // ------------------------------------------------------------ self-check (one line to the client log, never on screen)
  // How tomorrow's first visit will be diagnosed: browser, canvas sizes, pixel ratio, the sound context after the
  // first gesture, worklet support, and how long the page took to have its first render ready.
  function perfNow() {
    try { if (root.performance && typeof root.performance.now === "function") return Math.round(root.performance.now()); } catch (e) { /* fine */ }
    return null;
  }
  var CANVASES = ["scene-canvas", "chart-canvas", "pad-canvas", "keys-canvas", "curve-canvas", "oled-canvas", "servo-canvas"];
  function selfCheckLine(kind) {
    var nav = root.navigator || {}, cv = {};
    CANVASES.forEach(function (id) {
      var c = EL[id];
      if (c) cv[id] = { css: [Number(c.clientWidth) || 0, Number(c.clientHeight) || 0], backing: [Number(c.width) || 0, Number(c.height) || 0] };
    });
    var ai = null;
    try { ai = audio && audio.info ? audio.info() : null; } catch (e) { ai = { error: String(e && e.message || e) }; }
    return "selfcheck " + kind + " " + JSON.stringify({
      ua: String(nav.userAgent || ""), dpr: Number(root.devicePixelRatio) || null,
      viewport: [Number(root.innerWidth) || null, Number(root.innerHeight) || null],
      canvases: cv, audio: ai,
      audioWorkletNode: typeof root.AudioWorkletNode === "function",
      first_gesture_ms: S.firstGestureAt === undefined ? null : S.firstGestureAt,
      first_render_ready_ms: S.firstRenderMs === undefined ? null : S.firstRenderMs,
      need_play_press: !!S.needGesture, lang: S.lang, missing_ids: missing.slice(0, 20)
    });
  }
  function writeSelfCheck(kind) {
    if (S.selfChecked[kind]) return;
    S.selfChecked[kind] = true;
    try {
      var p = api && api.post ? api.post("/api/v1/clientlog", { msg: selfCheckLine(kind) }) : null;
      if (p && p.then) p.then(null, function () { /* the log is best effort */ });
    } catch (e) { /* the log is best effort */ }
  }
  function firstRenderReady() {
    if (S.firstRenderMs !== undefined) return;
    S.firstRenderMs = perfNow();
    // after confirmRunning has had its chance, so the line carries the context state that playback really met
    env.setTimeout(function () { writeSelfCheck("first_render"); }, RUN_WAIT_MS + 300);
  }

  // ------------------------------------------------------------ pointer helpers
  // main (left) button only: a right-click / ctrl-click opens the context menu and its pointerup may never come
  function isMainButton(ev) {
    if (!ev) return true;
    if (ev.button !== undefined && ev.button !== 0) return false;
    return !(ev.ctrlKey && ev.pointerType === "mouse");
  }
  // a move with no button down means the drag already ended somewhere we did not see
  function mainButtonHeld(ev) { return !ev || ev.buttons === undefined || (ev.buttons & 1) === 1; }

  // ------------------------------------------------------------ drawing helpers
  // match the canvas backing store to its CSS size; returns backing pixels per CSS pixel
  function fit(c) {
    var D = Number(root.devicePixelRatio) || 1, cw = Number(c.clientWidth) || 0, ch = Number(c.clientHeight) || 0;
    if (cw > 0 && ch > 0) {
      var W = Math.round(cw * D), H = Math.round(ch * D);
      if (c.width !== W) c.width = W;
      if (c.height !== H) c.height = H;
      return D;
    }
    return 2;   // no layout (tests): the width/height attributes in v1.html are drawn at 2x
  }
  function ctx2d(c) {
    if (!c || c.stub || !c.getContext) return null;
    try { return c.getContext("2d"); } catch (e) { return null; }
  }
  // Canvas colours: the same values as the :root tokens in v1.html (a test compares them). Light theme only.
  var COL = { tension: "#131b2e", tensionHi: "#c8382a", surprise: "#5a657d", threshold: "#8a93a5",
              grid: "#e3e7ef", line: "#d5dbe8", muted: "#5a657d", faint: "#5a657d",
              sel: "rgba(31,79,191,0.12)", accent: "#1f4fbf", accentInk: "#ffffff", accentSoft: "#e8eefb",
              ink: "#131b2e", white: "#ffffff", like: "#1e7a4c", dislike: "#c8382a",
              padCold: "rgba(31,79,191,0.10)", padWarm: "rgba(161,92,0,0.12)", oledBg: "#000000", oledPx: "#ffffff" };
  var TENSION_HOT = 0.6;     // the chart marks tension above this in red (the scene's tension ring does the same)

  // Split a per-beat line into runs above / not above `thr`, cutting at the interpolated crossing.
  // values[k] sits at x = k + 0.5. Returns [{hi: bool, pts: [[x, v], ...]}], consecutive runs share their end point.
  function splitRuns(values, thr) {
    var out = [], cur = null, n = values ? values.length : 0;
    function push(hi, x, v) {
      if (!cur || cur.hi !== hi) { var start = cur ? cur.pts[cur.pts.length - 1] : null; cur = { hi: hi, pts: start ? [start] : [] }; out.push(cur); }
      cur.pts.push([x, v]);
    }
    for (var k = 0; k < n; k++) {
      var v = Number(values[k]) || 0, hi = v > thr;
      if (k > 0) {
        var a = Number(values[k - 1]) || 0, wasHi = a > thr;
        if (wasHi !== hi && a !== v) {
          var x = k - 0.5 + (thr - a) / (v - a);
          cur.pts.push([x, thr]);
          cur = { hi: hi, pts: [[x, thr]] }; out.push(cur);
        }
      }
      push(hi, k + 0.5, v);
    }
    return out;
  }

  // ------------------------------------------------------------ tension chart (whole piece)
  function chartGeom(c, D) {
    D = D || 2;
    var H = S.harmony, K = H && H.tension ? H.tension.length : 0;
    var padL = 17 * D, padR = 5 * D, top = 5 * D, axis = 20 * D;
    return { K: K, x0: padL, x1: c.width - padR, y0: top, y1: c.height - axis, M: (S.skeleton && S.skeleton.M) || 4,
             bx: function (beat) { return padL + (c.width - padL - padR) * (K ? beat / K : 0); } };
  }
  function playheadBeat() {
    var f = S.lastFrame;
    if (!f) return null;
    var b = (Number(f.beat) || 0) + (Number(f.phase) || 0);
    if (S.hold && S.render && S.render.frames && S.render.frames.length) {
      // inside a held loop the render's own beats count from its first frame; place them on the held bars
      var M = (S.skeleton && S.skeleton.M) || 4;
      b = S.hold.bar0 * M + (b - (Number(S.render.frames[0].beat) || 0));
    }
    return b;
  }
  function drawChart() {
    var c = $("chart-canvas"), g = ctx2d(c);
    if (!g) return;
    var D = fit(c), w = c.width, h = c.height, G = chartGeom(c, D);
    g.clearRect(0, 0, w, h);
    g.font = (14 * D) + "px PingFang SC, system-ui, sans-serif";
    if (!G.K) {
      g.fillStyle = COL.muted; g.textAlign = "center"; g.textBaseline = "middle";
      g.fillText(t("chart_empty"), w / 2, h / 2);
      return;
    }
    var H = S.harmony, yv = function (v) { return G.y1 - (G.y1 - G.y0) * clamp(v, 0, 1); };
    // selection (bars)
    var sel = S.hold ? { b0: S.hold.bar0, b1: S.hold.bar1 } : S.sel;
    if (sel) { g.fillStyle = COL.sel; g.fillRect(G.bx(sel.b0 * G.M), G.y0, G.bx(sel.b1 * G.M) - G.bx(sel.b0 * G.M), G.y1 - G.y0); }
    // bar lines and numbers
    var bars = Math.ceil(G.K / G.M), step = Math.max(1, Math.ceil(bars / 24));
    g.strokeStyle = COL.grid; g.lineWidth = 1; g.fillStyle = COL.faint; g.textAlign = "left"; g.textBaseline = "top";
    g.font = (13 * D) + "px ui-monospace, Menlo, monospace";
    for (var b = 0; b <= bars; b++) {
      var x = G.bx(b * G.M);
      g.beginPath(); g.moveTo(x, G.y0); g.lineTo(x, G.y1); g.stroke();
      if (b < bars && b % step === 0) g.fillText(String(b + 1), x + 3, G.y0);
    }
    g.strokeStyle = COL.line; g.beginPath(); g.moveTo(G.x0, G.y1); g.lineTo(G.x1, G.y1); g.stroke();
    g.fillStyle = COL.faint; g.textAlign = "right"; g.textBaseline = "middle";
    g.fillText("1", G.x0 - 6, yv(1)); g.fillText("0", G.x0 - 6, yv(0));
    // the 0.6 threshold: a thin dashed grey line
    g.strokeStyle = COL.threshold; g.lineWidth = D; if (g.setLineDash) g.setLineDash([4 * D, 4 * D]);
    g.beginPath(); g.moveTo(G.x0, yv(TENSION_HOT)); g.lineTo(G.x1, yv(TENSION_HOT)); g.stroke();
    if (g.setLineDash) g.setLineDash([]);
    // surprise (thin grey) then tension (thick: dark, red where it is above the threshold)
    function line(arr, col, lw) {
      g.strokeStyle = col; g.lineWidth = lw; g.beginPath();
      for (var k = 0; k < arr.length; k++) { var xx = G.bx(k + 0.5), yy = yv(Number(arr[k]) || 0); if (k) g.lineTo(xx, yy); else g.moveTo(xx, yy); }
      g.stroke();
    }
    if (H.surprise && H.surprise.length) line(H.surprise, COL.surprise, 1 * D);
    g.lineWidth = 2 * D; g.lineJoin = "round";
    splitRuns(H.tension, TENSION_HOT).forEach(function (run) {
      g.strokeStyle = run.hi ? COL.tensionHi : COL.tension; g.beginPath();
      run.pts.forEach(function (p, i) { var xx = G.bx(p[0]), yy = yv(p[1]); if (i) g.lineTo(xx, yy); else g.moveTo(xx, yy); });
      g.stroke();
    });
    // chord names along the axis, at each change, skipping ones that would overlap
    var chords = H.chords || [], lastX = -1e9, lastName = null;
    g.fillStyle = COL.ink; g.textAlign = "left"; g.textBaseline = "top"; g.font = (13 * D) + "px ui-monospace, Menlo, monospace";
    for (var i = 0; i < chords.length; i++) {
      var ch = chords[i], nm = ch && (ch.name || ch.roman);
      var k2 = ch && ch.k !== undefined ? ch.k : i;
      if (!nm || nm === lastName) continue;
      lastName = nm;
      var cx = G.bx(k2);
      if (cx < lastX) continue;              // would overlap the previous label
      g.fillText(String(nm), cx + D, G.y1 + 4 * D);
      var tw = g.measureText ? Number(g.measureText(String(nm)).width) || 0 : 0;
      lastX = cx + Math.max(tw, String(nm).length * 7.8 * D) + 6 * D;
    }
    // playhead
    var pb = playheadBeat();
    if (pb !== null && S.render) {
      var px = G.bx(pb);
      g.strokeStyle = COL.accent; g.lineWidth = D; g.beginPath(); g.moveTo(px, G.y0); g.lineTo(px, G.y1 + 2 * D); g.stroke();
    }
  }
  function chartBar(ev) {
    var c = $("chart-canvas"), r = c.getBoundingClientRect(), G = chartGeom(c, c.width / (r.width || c.width / 2 || 1));
    var sx = c.width / (r.width || c.width || 1);
    var x = (ev.clientX - r.left) * sx;
    var beat = clamp((x - G.x0) / Math.max(1, G.x1 - G.x0), 0, 0.9999) * G.K;
    return Math.floor(beat / G.M);
  }
  function chartDown(ev) {
    if (!S.harmony || S.hold || !isMainButton(ev)) return;
    var b = chartBar(ev);
    S.chartDrag = { start: b };
    S.sel = { b0: b, b1: b + 1 };
    try { if ($("chart-canvas").setPointerCapture && ev.pointerId !== undefined) $("chart-canvas").setPointerCapture(ev.pointerId); } catch (e) { /* fine */ }
    drawChart(); showHold();
  }
  function chartMove(ev) {
    if (!S.chartDrag) return;
    if (!mainButtonHeld(ev)) { S.chartDrag = null; return; }
    var b = chartBar(ev), a = S.chartDrag.start;
    S.sel = { b0: Math.min(a, b), b1: Math.max(a, b) + 1 };
    drawChart(); showHold();
  }
  function chartUp() { S.chartDrag = null; }

  // ------------------------------------------------------------ feel pad drawing
  function drawPad() {
    var c = $("pad-canvas"), g = ctx2d(c);
    if (!g) return;
    var D = fit(c), w = c.width, h = c.height;
    g.clearRect(0, 0, w, h);
    // a faint cold-to-warm wash: it shows the x axis (colour temperature), it is not decoration
    var grad = g.createLinearGradient ? g.createLinearGradient(0, 0, w, 0) : null;
    if (grad) { grad.addColorStop(0, COL.padCold); grad.addColorStop(1, COL.padWarm); g.fillStyle = grad; g.fillRect(0, 0, w, h); }
    g.strokeStyle = COL.grid; g.lineWidth = 1;
    for (var i = 1; i < 4; i++) {
      g.beginPath(); g.moveTo(w * i / 4, 0); g.lineTo(w * i / 4, h); g.stroke();
      g.beginPath(); g.moveTo(0, h * i / 4); g.lineTo(w, h * i / 4); g.stroke();
    }
    var x = S.pad.x * w, y = (1 - S.pad.y) * h;
    g.strokeStyle = COL.ink; g.lineWidth = 2;
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.globalAlpha = 0.25; g.stroke(); g.globalAlpha = 1;
    g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.globalAlpha = 0.25; g.stroke(); g.globalAlpha = 1;
    g.fillStyle = COL.accent; g.beginPath(); g.arc(x, y, 7 * D, 0, Math.PI * 2); g.fill();
    g.strokeStyle = COL.white; g.lineWidth = 1.5 * D; g.stroke();
  }

  // ------------------------------------------------------------ learning curve
  function drawCurve() {
    var c = $("curve-canvas"), g = ctx2d(c);
    if (!g) return;
    var D = fit(c);
    var w = c.width, h = c.height, hs = S.history;
    g.clearRect(0, 0, w, h);
    g.strokeStyle = COL.line; g.lineWidth = 1;
    g.beginPath(); g.moveTo(0, h - 1); g.lineTo(w, h - 1); g.stroke();
    if (!hs.length) return;
    var lo = Infinity, hi = -Infinity;
    hs.forEach(function (p) { var v = Number(p.score) || 0; if (v < lo) lo = v; if (v > hi) hi = v; });
    if (hi - lo < 1e-6) { lo -= 0.5; hi += 0.5; }
    var X = function (i) { return hs.length === 1 ? w / 2 : 14 + (w - 28) * i / (hs.length - 1); };
    var Y = function (v) { return h - 12 - (h - 24) * (v - lo) / (hi - lo); };
    g.strokeStyle = COL.ink; g.lineWidth = D; g.beginPath();
    hs.forEach(function (p, i) { var x = X(i), y = Y(Number(p.score) || 0); if (i) g.lineTo(x, y); else g.moveTo(x, y); });
    g.stroke();
    hs.forEach(function (p, i) {
      g.fillStyle = p.verdict === "dislike" ? COL.dislike : COL.like;
      g.beginPath(); g.arc(X(i), Y(Number(p.score) || 0), 3 * D, 0, Math.PI * 2); g.fill();
    });
  }

  // ------------------------------------------------------------ readout and device preview
  function chordLabel(ch) {
    if (!ch) return "-";
    var n = ch.name || "", r = ch.roman || "";
    return n && r ? n + " · " + r : (n || r || "-");
  }
  function showReadout(f) {
    var sk = S.skeleton;
    if (!sk) { $("ro-chord").textContent = "-"; $("ro-key").textContent = "-"; $("ro-tempo").textContent = "-"; $("ro-time").textContent = "-"; return; }
    var kn = keyName(sk.tonic, sk.mode, S.settings.transpose);
    $("ro-key").textContent = t(kn.minor ? "key_minor" : "key_major", { k: kn.name });
    var bpm = Number(sk.bpm) || 0, tempo = S.render && S.render.settings ? Number(S.render.settings.tempo) || 1 : S.settings.tempo;
    $("ro-tempo").textContent = bpm ? t("tempo_val", { n: Math.round(bpm * tempo) }) : "-";
    if (f) {
      $("ro-chord").textContent = chordLabel(f.chord);
      $("ro-time").textContent = fmtTime(f.t) + " / " + fmtTime(S.render && S.render.duration);
    }
  }
  function showDevice(f) {
    $("dev-caption").textContent = deviceCaption();
    var c = $("oled-canvas"), g = ctx2d(c);
    if (g) {
      var w = c.width, h = c.height;
      // the OLED stays black with white pixels, like the real screen
      g.fillStyle = COL.oledBg; g.fillRect(0, 0, w, h);
      var lines = f && f.oled ? f.oled.slice(0, 4) : [];
      g.fillStyle = COL.oledPx; g.textAlign = "left"; g.textBaseline = "top";
      g.font = "bold 20px ui-monospace, Menlo, monospace";   // 21 chars x 12 px fits the 256 px (2x) width
      for (var i = 0; i < lines.length; i++) g.fillText(String(lines[i]).slice(0, 21), 2, 4 + i * 32);
    }
    var deg = f && typeof f.servo_deg === "number" ? f.servo_deg : null;
    $("servo-out").textContent = deg === null ? "-" : t("servo_out", { n: Math.round(deg) });
    var sc = $("servo-canvas"), sg = ctx2d(sc);
    if (sg) {
      var W = sc.width, Hh = sc.height, cx = W / 2, cy = Hh - 12, rad = Math.min(W / 2 - 10, Hh - 24);
      sg.clearRect(0, 0, W, Hh);
      var ang = function (d) { return Math.PI - d * Math.PI / 180; };   // 0 deg at the right, 180 at the left; real servo geometry
      sg.strokeStyle = COL.line; sg.lineWidth = 3;
      sg.beginPath(); sg.arc(cx, cy, rad, Math.PI, 2 * Math.PI); sg.stroke();
      sg.strokeStyle = COL.accent; sg.lineWidth = 6;    // the working range 70..110
      sg.beginPath(); sg.arc(cx, cy, rad, -ang(70), -ang(110), false); sg.stroke();   // short arc, clockwise on screen
      sg.fillStyle = COL.muted; sg.font = "26px ui-monospace, Menlo, monospace"; sg.textAlign = "center"; sg.textBaseline = "bottom";
      [70, 90, 110].forEach(function (d) {
        var a = ang(d);
        sg.fillText(String(d), cx + Math.cos(a) * (rad - 28), cy - Math.sin(a) * (rad - 28) + 10);
      });
      if (deg !== null) {
        var a2 = ang(clamp(deg, 0, 180));
        sg.strokeStyle = COL.ink; sg.lineWidth = 4;
        sg.beginPath(); sg.moveTo(cx, cy); sg.lineTo(cx + Math.cos(a2) * rad, cy - Math.sin(a2) * rad); sg.stroke();
      }
      sg.fillStyle = COL.ink; sg.beginPath(); sg.arc(cx, cy, 6, 0, Math.PI * 2); sg.fill();
    }
  }

  // ------------------------------------------------------------ the frame loop
  function frameLoop(now) {
    try { frameStep(now); } catch (e) { once("ui.frame", e); }
    try { if (scene && scene.tick) scene.tick(now); } catch (e) { once("scene.tick", e); }
    env.raf(frameLoop);
  }
  function frameStep(now) {
    if (S.busy || S.rec) showStatus();     // elapsed seconds while waiting
    if (S.rec) {
      var sec = (env.now() - S.rec.since) / 1000;
      $("mic-time").textContent = fmtTime(sec);
      if (sec >= MIC_MAX_S) guard("ui.micStop", micStop)();
    }
    if (!S.render || !audio) return;
    var pos = 0;
    // stopped: show where Play will resume, not the start
    try { pos = S.playing ? (Number(audio.position()) || 0) : (Number(S.pausedAt) || 0); } catch (e) { once("audio.position", e); }
    var hz = Number(S.render.frames_hz) || FRAMES_HZ;
    var idx = Math.floor(pos * hz);
    var f = frameAt(S.render, pos);
    if (scene) {
      try { if (f) scene.setFrame(f, pos); } catch (e) { once("scene.setFrame", e); }
      try { scene.setSpectrum(audio.spectrum()); } catch (e) { once("scene.setSpectrum", e); }
    }
    if (S.playing && audio.isPlaying && !audio.isPlaying() && !S.hold) { S.playing = false; S.pausedAt = 0; showButtons(); }
    if (f && idx !== S.lastFrameIdx) {
      S.lastFrameIdx = idx; S.lastFrame = f;
      showReadout(f); drawChart(); showDevice(f);
    }
  }

  // ------------------------------------------------------------ wiring
  function bindAll() {
    on("lang-zh", "click", function () { setLang("zh"); });
    on("guide-btn", "click", function () { openWelcome(); });
    on("welcome-close", "click", function () { closeWelcome(); });
    on("welcome", "click", function (ev) { if (ev && ev.target === $("welcome")) closeWelcome(); });   // the dimmed area around the panel
    on("lang-en", "click", function () { setLang("en"); });
    on("demo-0", "click", function () { return openDemo(0); });
    on("demo-1", "click", function () { return openDemo(1); });
    on("demo-2", "click", function () { return openDemo(2); });
    on("file-btn", "click", function () { ensureAudio(); $("file-input").click(); });
    on("file-input", "change", function (ev) {
      var f = ev && ev.target && ev.target.files ? ev.target.files[0] : null;
      var p = openFile(f);
      try { $("file-input").value = ""; } catch (e) { /* fine */ }
      return p;
    });
    // dragenter/dragleave also fire when crossing the zone's own children: count them so the text does not flicker
    var dragDepth = 0;
    function dropOver(on) {
      if ($("drop").getAttribute("data-over") === (on ? "true" : "false")) return;
      $("drop").setAttribute("data-over", on ? "true" : "false"); $("t-drop").textContent = t(on ? "drop_over" : "drop");
    }
    on("drop", "dragenter", function (ev) { if (ev.preventDefault) ev.preventDefault(); dragDepth++; dropOver(true); });
    on("drop", "dragover", function (ev) { if (ev.preventDefault) ev.preventDefault(); dropOver(true); });
    on("drop", "dragleave", function () { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) dropOver(false); });
    on("drop", "drop", function (ev) {
      if (ev.preventDefault) ev.preventDefault();
      dragDepth = 0; dropOver(false);
      var f = ev.dataTransfer && ev.dataTransfer.files ? ev.dataTransfer.files[0] : null;
      return openFile(f);
    });
    // a drop that misses the zone must not navigate away from the page
    if (root.addEventListener) {
      root.addEventListener("dragover", function (ev) { if (ev.preventDefault) ev.preventDefault(); });
      root.addEventListener("drop", function (ev) { if (ev.preventDefault) ev.preventDefault(); });
      // the first press or key anywhere on the page turns the sound on (a dropped file alone does not count as a
      // user gesture, so a drop-first visit gets its context resumed by the next click wherever it lands)
      var firstGesture = function () {
        if (S.firstGestureAt === undefined) S.firstGestureAt = perfNow();
        ensureAudio();
      };
      root.addEventListener("pointerdown", firstGesture, true);
      root.addEventListener("keydown", firstGesture, true);
      root.addEventListener("keydown", guard("ui.keydown", onKeyDown));
      root.addEventListener("keyup", guard("ui.keyup", onKeyUp));
      root.addEventListener("blur", guard("ui.blur", allNotesOff));
      root.addEventListener("resize", guard("ui.resize", function () { if (scene && scene.resize) scene.resize(); drawChart(); drawPad(); drawKeys(); drawCurve(); }));
    }
    on("mic-btn", "click", micClick);
    on("kv-061", "click", function () { return setKeyVoice("cdr061"); });
    on("kv-v1", "click", function () { return setKeyVoice("v1"); });
    on("keys-canvas", "pointerdown", function (ev) {
      if (!isMainButton(ev)) return;
      ensureAudio();
      var m = keysPointer(ev);
      if (m === null || S.keys.down[m]) return;
      S.keys.mouse = m;
      return noteOn(m);
    });
    var mouseUp = function () { if (S.keys.mouse !== undefined && S.keys.mouse !== null) { noteOff(S.keys.mouse); S.keys.mouse = null; } };
    on("keys-canvas", "pointerup", mouseUp);
    on("keys-canvas", "pointerleave", mouseUp);
    on("play-btn", "click", togglePlay);
    STEMS.forEach(function (s) { on("stem-" + s, "click", function (ev) { stemClick(s, ev); }); });
    [0, 1, 2, 3].forEach(function (i) { on("prism-" + i, "click", function () { return choosePrism(i); }); });
    on("pad-canvas", "pointerdown", function (ev) {
      if (!isMainButton(ev)) return;
      ensureAudio();
      S.padDrag = true;
      try { if ($("pad-canvas").setPointerCapture && ev.pointerId !== undefined) $("pad-canvas").setPointerCapture(ev.pointerId); } catch (e) { /* fine */ }
      var p = padEventXY(ev); padMoved(p.x, p.y);
    });
    on("pad-canvas", "pointermove", function (ev) {
      if (!S.padDrag) return;
      if (!mainButtonHeld(ev)) { S.padDrag = false; return; }     // its pointerup was lost (context menu)
      var p = padEventXY(ev); padMoved(p.x, p.y);
    });
    on("pad-canvas", "pointerup", function () { S.padDrag = false; });
    on("pad-canvas", "pointercancel", function () { S.padDrag = false; });
    on("pad-canvas", "lostpointercapture", function () { S.padDrag = false; });
    on("pad-canvas", "keydown", function (ev) {
      var d = { ArrowLeft: [-0.05, 0], ArrowRight: [0.05, 0], ArrowUp: [0, 0.05], ArrowDown: [0, -0.05] }[ev.key];
      if (!d) return;
      if (ev.preventDefault) ev.preventDefault();
      if (ev.stopPropagation) ev.stopPropagation();
      padMoved(S.pad.x + d[0], S.pad.y + d[1]);
    });
    SLIDERS.forEach(function (k) { on("sl-" + k, "input", function () { sliderMoved(k); }); });
    on("sel-airkind", "change", function () {
      S.settings = clampSettings({ air_kind: $("sel-airkind").value }, S.settings);
      if (S.settings.air_kind !== "none" && S.settings.air < 0.05) S.settings.air = 0.3;
      showSliders(); scheduleRender();
    });
    on("like-btn", "click", function () { return sendFeedback("like"); });
    on("dislike-btn", "click", function () { return sendFeedback("dislike"); });
    on("ab-btn", "click", makeAB);
    on("ab-061", "click", function () { return switchAB("cdr061"); });
    on("ab-v1", "click", function () { return switchAB("v1"); });
    on("hold-btn", "click", holdStart);
    on("hold-stop", "click", holdStop);
    on("chart-canvas", "pointerdown", chartDown);
    on("chart-canvas", "pointermove", chartMove);
    on("chart-canvas", "pointerup", chartUp);
    on("chart-canvas", "pointercancel", chartUp);
    on("chart-canvas", "lostpointercapture", chartUp);
  }

  var ui = {
    init: init,
    padToSettings: padToSettings,
    DICT: DICT,
    IDS: IDS,
    _env: env,
    _: { clampSettings: clampSettings, settingsToPad: settingsToPad, keyToMidi: keyToMidi, frameAt: frameAt,
         mapPosition: mapPosition, keyName: keyName, state: S, renderQueue: R, t: t, STATIC: STATIC, ARIA: ARIA,
         COL: COL, splitRuns: splitRuns, TENSION_HOT: TENSION_HOT, welcomeModel: welcomeModel, WELCOME_AREAS: WELCOME_AREAS,
         WELCOME_NOTES: WELCOME_NOTES, WELCOME_KEY: WELCOME_KEY, openWelcome: openWelcome, closeWelcome: closeWelcome }
  };
  DuetV1.ui = ui;

  if (typeof module !== "undefined" && module.exports) {
    module.exports = ui;
  } else if (root.document) {
    if (root.document.readyState === "loading") root.document.addEventListener("DOMContentLoaded", function () { init(); });
    else init();
  }
})(typeof window !== "undefined" ? window : globalThis);

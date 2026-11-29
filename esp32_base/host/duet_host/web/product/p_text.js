/* Duet product page: window.DuetP.text — every string on the page, Chinese (default) and English.
 * t(key, vars) fills {name} placeholders. Strings that come from the bundle or the server (labels, reasons) are
 * not in here: they arrive with their own _zh / _en pair.
 */
(function (root) {
  "use strict";
  var DuetP = root.DuetP = root.DuetP || {};

  var DICT = {
    doc_title: { zh: "Duet · 桌上的同伴", en: "Duet · a desk companion" },
    brand: { zh: "Duet", en: "Duet" },
    lang_group: { zh: "语言", en: "Language" },
    lang_zh: { zh: "中文", en: "中文" },
    lang_en: { zh: "English", en: "English" },
    insp_open: { zh: "拆开看", en: "Look inside" },
    insp_close: { zh: "收起", en: "Close" },
    song_pick: { zh: "换一首", en: "Song" },
    licence: { zh: "许可：{l}", en: "Licence: {l}" },
    no_song: { zh: "还没有可放的歌：结果包和本机备用曲子都没读到。", en: "No song to play yet: neither the bundle nor the built-in fallback was found." },
    info_error: { zh: "读不到服务器（{e}）。页面会每分钟再试一次。", en: "Cannot reach the server ({e}). The page tries again every minute." },

    // transport and switches
    play: { zh: "播放", en: "Play" },
    pause: { zh: "暂停", en: "Pause" },
    loading: { zh: "载入中…", en: "Loading…" },
    gesture_hint: { zh: "按一下播放，浏览器才允许出声。", en: "Press Play once: the browser allows sound only after a press." },
    voice_h: { zh: "谁在唱", en: "Who sings" },
    voice_note: { zh: "同一首歌换个人唱，从当前位置接着放。", en: "The same song in another voice, from the same place." },
    voice_note_vc: { zh: "转换声线（voice conversion）：模型把原唱换成另一个人的音色，旋律和歌词不变；是之前在 Colab 上用 Seed-VC 算好的。",
      en: "Converted voices were made earlier on Colab by a voice-conversion model (Seed-VC): same tune and words, another person's timbre." },
    voice_note_one: { zh: "目前只有原唱，转换声线还没算好。", en: "Only the original singer so far; the converted voices are not ready yet." },
    voice_note_elsewhere: { zh: "这个版本只有原唱；转换声线在「{tb}」里，换过去就能挑。", en: "This version has only the original singer; the converted voices are in “{tb}”." },
    voice_fallback: { zh: "现在没有真人歌声：Colab 的结果还没传过来，这里放的是本机自带的备用曲子，旋律由合成器代唱。",
      en: "No human voice yet: the Colab results have not arrived, so this is the built-in fallback piece and a synthesiser plays the tune." },
    voice_muted: { zh: "人声暂时静音：当前伴奏没有和歌声对齐。", en: "The voice is muted for now: the chosen backing is not aligned with it." },
    backing_h: { zh: "伴奏", en: "Backing" },
    backing_note: { zh: "在同一个位置换一套伴奏。", en: "Another backing at the same place in the song." },
    backing_unaligned: { zh: "「{name}」没有和歌声对齐：选它时人声静音，它自己从头循环（{s} 秒一圈）。",
      en: "“{name}” is not aligned with the voice: choosing it mutes the voice, and it loops on its own ({s} s)." },
    tb_h: { zh: "速度与调", en: "Tempo and key" },
    tb_note: { zh: "换版本时停在歌里同一句上。", en: "Switching keeps the same line of the song." },
    tb_fell_back: { zh: "这个版本里没有「{name}」，先换成了「{to}」。", en: "This version has no “{name}”, so “{to}” plays for now." },
    switch_loading: { zh: "「{name}」载入中，先放着原来的。", en: "Loading “{name}”; the previous one keeps playing." },
    switch_error: { zh: "「{name}」没载入成功（{e}）。", en: "“{name}” failed to load ({e})." },
    kind_synth: { zh: "合成器代唱，不是人声", en: "synthesiser, not a human voice" },

    // grounding strip
    wd_0: { zh: "周日", en: "Sunday" }, wd_1: { zh: "周一", en: "Monday" }, wd_2: { zh: "周二", en: "Tuesday" },
    wd_3: { zh: "周三", en: "Wednesday" }, wd_4: { zh: "周四", en: "Thursday" }, wd_5: { zh: "周五", en: "Friday" },
    wd_6: { zh: "周六", en: "Saturday" },
    weather_unknown: { zh: "天气未知（离线）", en: "Weather unknown (offline)" },
    weather_temp: { zh: "{w} {c}°C", en: "{w}, {c}°C" },
    dark_yes: { zh: "外面天黑了", en: "Dark outside" },
    dark_no: { zh: "外面天亮着", en: "Light outside" },
    dark_unknown: { zh: "不知道外面天黑没黑", en: "Daylight unknown" },
    ctx_error: { zh: "读不到此刻的情况", en: "Could not read the moment" },

    // now playing
    now_h: { zh: "正在放", en: "Now playing" },
    now_paused: { zh: "已暂停", en: "Paused" },
    now_idle: { zh: "还没开始放", en: "Not playing yet" },
    chord: { zh: "和弦 {name}", en: "Chord {name}" },
    chord_unknown: { zh: "和弦未知", en: "Chord unknown" },
    chorus_mark: { zh: "副歌（chorus）", en: "Chorus" },
    no_chorus: { zh: "这首歌没标出副歌。", en: "No chorus is marked in this song." },
    bar_label: { zh: "播放位置，可以点或用左右键跳", en: "Position; click or use the arrow keys to move" },
    src_bundle: { zh: "声音来自 Colab 算好的结果包，第 {rev} 版（{date}）。", en: "Audio from the Colab result bundle, revision {rev} ({date})." },
    src_newer: { zh: "服务器上已经有新的结果包（第 {rev} 版）：刷新页面就会用上。", en: "A newer bundle (revision {rev}) is on the server: reload the page to use it." },
    src_fallback: { zh: "声音来自本机备用曲子，没有真人歌声。", en: "Audio from the built-in fallback piece, with no human voice." },
    unaligned_pos: { zh: "{name} 自己循环：{p} / {d}", en: "{name} looping on its own: {p} / {d}" },
    ramp_owns: { zh: "上面的播放让给了「麻木 → 动能」里的渐快。", en: "Playback above has given way to the speed-up in “Stuck → moving”." },

    // card common
    why: { zh: "为什么响", en: "Why it sounded" },
    manual: { zh: "手动", en: "manual" },
    demo: { zh: "演示", en: "demo" },
    synth_standin: { zh: "这些单音用页面里的小合成器（synth）弹，是开发板自己那个合成器的替身。",
      en: "Single notes come from a small synthesiser in the page, standing in for the board's own." },
    missed_note: { zh: "{time} 该响一个音，但页面还没被按过，浏览器不让出声。", en: "At {time} a note should have sounded, but the page had not been pressed yet, so the browser blocked it." },

    // card 1
    c1_t: { zh: "悬浮 → 抓地", en: "Floating → grounded" },
    c1_lead: { zh: "它看着此刻：几点、天气、天亮没亮，并据此挑演法。", en: "It watches the moment (hour, weather, daylight) and picks how to play from it." },
    band_morning: { zh: "早上", en: "morning" }, band_day: { zh: "白天", en: "daytime" }, band_dusk: { zh: "傍晚", en: "dusk" },
    band_night: { zh: "晚上", en: "evening" }, band_late: { zh: "深夜", en: "late night" },
    c1_band: { zh: "现在是{b}", en: "It is {b}" },
    c1_suggest: { zh: "它建议：{r}", en: "It suggests: {r}" },
    c1_learned: { zh: "这个建议参考了你之前的反馈。", en: "This takes your earlier answers into account." },
    c1_use: { zh: "用这个建议", en: "Use this" },
    c1_chime_on: { zh: "整点哼一句：开", en: "Hourly line: on" },
    c1_chime_off: { zh: "整点哼一句：关", en: "Hourly line: off" },
    c1_chime_note: { zh: "每到整点，盒子哼出歌里的下一句；早上高一个八度，晚上低一个八度。", en: "On the hour the box hums the next line of the song: an octave up in the morning, an octave down at night." },
    c1_now: { zh: "现在响一次（手动）", en: "Play one now (manual)" },
    c1_rain_auto: { zh: "雨声：跟着天气", en: "Rain: follows the weather" },
    c1_rain_on: { zh: "雨声：手动打开", en: "Rain: switched on by hand" },
    c1_rain_off: { zh: "雨声：手动关上", en: "Rain: switched off by hand" },
    c1_why_none: { zh: "还没响过。", en: "Nothing has sounded yet." },
    c1_why_chime: { zh: "{time} 整点到了，哼了第 {n} 句。", en: "It turned {time}, so it hummed line {n}." },
    c1_why_manual: { zh: "{time} 你按了“现在响一次”（手动），哼了第 {n} 句。", en: "At {time} you pressed “Play one now” (manual): line {n}." },
    c1_missed_locked: { zh: "{time} 的整点没响：页面还没被按过，浏览器不让出声。", en: "The {time} chime did not sound: the page had not been pressed yet, so the browser blocked sound." },
    c1_missed_manual: { zh: "{time} 你按了“现在响一次”，但浏览器还没允许出声：再按一次页面上的任意按钮试试。", en: "At {time} you pressed “Play one now”, but the browser has not allowed sound yet: press any button on the page and try again." },
    c1_missed_late: { zh: "{time} 的整点错过了：页面在后台，浏览器把计时放慢了。", en: "The {time} chime was missed: the tab was in the background and the browser slowed its timers." },
    c1_no_melody: { zh: "这首歌还没有旋律分析，整点没有句子可哼。", en: "This song has no melody analysis yet, so there is no line to hum." },
    c1_rain_why_auto: { zh: "雨声开着：天气服务 Open-Meteo 说这里现在在下雨。", en: "Rain is on: the Open-Meteo weather service reports rain here right now." },
    c1_rain_why_manual: { zh: "雨声开着：是你手动打开的，不是因为下雨。", en: "Rain is on because you switched it on, not because it is raining." },
    c1_rain_none: { zh: "这个版本没有雨声层。", en: "This version has no rain layer." },

    // card 2
    c2_t: { zh: "琐碎 → 崇高", en: "Small things → a whole" },
    c2_lead: { zh: "每做完一件小事，记下歌里的一个音；攒够了，结算时会接上副歌。", en: "Each small thing you finish adds one note of the song; with enough, settling the day opens into the chorus." },
    c2_count: { zh: "今天 {n} / {k}", en: "Today {n} / {k}" },
    c2_done: { zh: "完成了一件小事", en: "Finished a small thing" },
    c2_settle: { zh: "结算今天", en: "Settle today" },
    c2_shell: { zh: "命令行的 tools/duet_done.sh 也能记一笔，比如每次 git commit 之后。", en: "tools/duet_done.sh on the command line adds one too, for example after each git commit." },
    c2_page_label: { zh: "页面按钮", en: "page button" },
    c2_why_none: { zh: "今天还没记下音。", en: "No notes today yet." },
    c2_why_event: { zh: "{time} 你按了“完成了一件小事”（手动），记下第 {n} 个音。", en: "At {time} you pressed “Finished a small thing” (manual): note {n}." },
    c2_why_other: { zh: "{time} 有一件事完成了（{label}），记下第 {n} 个音。", en: "At {time} something was finished ({label}): note {n}." },
    c2_why_settle: { zh: "你按了“结算今天”：放了今天的 {n} 个音。", en: "You pressed “Settle today”: it played today's {n} notes." },
    c2_why_bloom: { zh: "你按了“结算今天”：放了今天的 {n} 个音，够数了，接上副歌（{r}）。", en: "You pressed “Settle today”: {n} notes, enough, so it opened into the chorus ({r})." },
    c2_short: { zh: "还差 {k} 件；现在结算只放收集到的音，不接副歌。", en: "{k} more to go; settling now plays only the collected notes, without the chorus." },
    c2_ready: { zh: "够数了：结算时会接上副歌。", en: "Enough: settling will open into the chorus." },
    c2_settled: { zh: "今天已经结算过。", en: "Today has been settled." },
    c2_no_chorus: { zh: "这首歌没标出副歌，结算只放收集到的音。", en: "No chorus is marked in this song, so settling plays only the collected notes." },
    c2_no_melody: { zh: "这首歌还没有旋律分析，记下的音放不出来。", en: "This song has no melody analysis yet, so the notes cannot be played." },
    c2_marks: { zh: "今天的音，一格一件事", en: "Today's notes, one mark per thing" },
    c2_missed_other: { zh: "{time} 有一件事完成了（{label}），该响第 {n} 个音，但页面还没被按过，浏览器不让出声。", en: "At {time} something was finished ({label}) and note {n} was due, but the page had not been pressed yet, so the browser blocked it." },
    c2_sim: { zh: "（模拟）", en: "(simulated)" },
    c2_error: { zh: "没记上：{e}", en: "Not recorded: {e}" },

    // card 3
    c3_t: { zh: "麻木 → 动能", en: "Stuck → moving" },
    c3_lead: { zh: "按一下：先放慢，再一点点加快，你真动起来了它就退下。长按（今天不行）：先陪你低着，再慢慢亮起来。",
      en: "Press: it starts slow and speeds up bit by bit, then steps back once you are really working. Hold (a bad day): it stays low with you first, then slowly brightens." },
    c3_btn: { zh: "按一下 · 长按", en: "Press · hold" },
    c3_btn_aria: { zh: "起步按钮：短按开始渐快，长按表示今天不行", en: "Start button: press to speed up gradually, hold for a bad day" },
    c3_stop: { zh: "停下", en: "Stop" },
    c3_demo: { zh: "演示速度：把几分钟压成一分钟左右", en: "Demo speed: squeezes the minutes into about one" },
    c3_mode_idle: { zh: "没在放", en: "Not running" },
    c3_mode_start: { zh: "起步中", en: "Getting going" },
    c3_mode_low: { zh: "陪着低一会儿", en: "Staying low with you" },
    c3_rate: { zh: "速度 {r}×", en: "Speed {r}×" },
    c3_activity: { zh: "键盘鼠标：{idle} 秒没动，已经连续在动 {streak} 秒", en: "Keyboard and mouse: idle {idle} s, active for {streak} s in a row" },
    c3_activity_off: { zh: "读不到键盘鼠标的活动（{r}），所以不会自动退下。", en: "Cannot read keyboard and mouse activity ({r}), so it will not step back by itself." },
    c3_activity_note: { zh: "只看多久没碰键盘鼠标，不读按了什么。", en: "It only reads how long since the last key or mouse input, never what was typed." },
    c3_why_none: { zh: "还没按过。", en: "Not pressed yet." },
    c3_why_start: { zh: "{time} 你按了一下（{src}），从 {r}× 开始慢慢加快。", en: "At {time} you pressed it ({src}): starting at {r}× and speeding up slowly." },
    c3_why_low: { zh: "{time} 你长按了（{src}）：先用深夜慢版、声音调暗，再慢慢打开。", en: "At {time} you held it ({src}): the night version, darker at first, then opening up slowly." },
    c3_why_faded: { zh: "你已经连续动了 {s} 秒，它退下了。", en: "You had been active for {s} s, so it stepped back." },
    c3_why_stop_press: { zh: "{time} 你又按了一下（{src}）：停下。", en: "At {time} you pressed it again ({src}): stopped." },
    c3_why_stop: { zh: "你按了“停下”。", en: "You pressed “Stop”." },
    c3_why_error: { zh: "没放起来：{e}", en: "Could not start: {e}" },
    src_mouse: { zh: "鼠标", en: "mouse" }, src_touch: { zh: "触屏", en: "touch" }, src_pen: { zh: "笔", en: "pen" },
    src_key: { zh: "键盘", en: "keyboard" }, src_device: { zh: "盒子预览上的按钮，模拟", en: "the button on the box preview, simulated" },
    c3_demo_tag: { zh: "（演示速度）", en: "(demo speed)" },
    c3_demo_running: { zh: "这是演示速度：几分钟被压成了一分钟左右。", en: "This is demo speed: the minutes are squeezed into about one." },
    c3_no_night: { zh: "没有深夜慢版，长按用原速版调暗。", en: "There is no night version, so a hold uses the original, darkened." },

    // card 4
    c4_t: { zh: "孤独 → 同伙", en: "Alone → company" },
    c4_lead: { zh: "告诉它舒不舒服，它记住你在什么样的时刻喜欢什么样的演法。", en: "Tell it whether this feels right and it remembers which version you liked at which kind of moment." },
    c4_good: { zh: "舒服", en: "Feels right" },
    c4_change: { zh: "换个味", en: "Change it" },
    c4_echo: { zh: "{date}", en: "{date}" },
    c4_echo_lead: { zh: "像现在这样的时刻，你那天说过舒服：", en: "At a moment like this you said it felt right on:" },
    c4_bring: { zh: "带回那天的演法", en: "Bring back that day's version" },
    c4_no_echo: { zh: "还没有可以想起的那天：要在另一天、像现在这样的时刻说过“舒服”，这里才会出现那一天。", en: "No earlier day to recall yet: one appears once you have said “Feels right” on another day at a moment like this." },
    c4_count: { zh: "已记住 {n} 次反馈。", en: "{n} answers remembered." },
    c4_why_none: { zh: "还没反馈过。", en: "No answers yet." },
    c4_why_good: { zh: "{time} 你说“舒服”：记住了 {r}。", en: "At {time} you said it felt right: remembered {r}." },
    c4_why_change: { zh: "{time} 你说“换个味”：换成 {r}。", en: "At {time} you asked for a change: now {r}." },
    c4_why_echo: { zh: "按 {date} 那天的演法：{r}。", en: "Playing it the way of {date}: {r}." },
    c4_error: { zh: "没记上：{e}", en: "Not recorded: {e}" },

    // device
    dev_h: { zh: "盒子", en: "The box" },
    dev_oled: { zh: "128×64 小屏（OLED）会显示的四行字", en: "The four lines the 128×64 OLED screen would show" },
    dev_light: { zh: "灯：{m}", en: "Light: {m}" },
    rgb_steady: { zh: "常亮", en: "steady" }, rgb_breathe: { zh: "呼吸", en: "breathing" }, rgb_off: { zh: "关", en: "off" },
    dev_btn: { zh: "按钮", en: "Button" },
    dev_btn_note: { zh: "和“麻木 → 动能”里的大圆按钮是同一个。", en: "The same button as the big round one in “Stuck → moving”." },
    dev_caption: { zh: "开发板还没接到这个页面。这里画的是它会显示的样子，什么都没有发给它。", en: "The board is not connected to this page yet. This shows what it would display; nothing is sent to it." },
    dev_src_page: { zh: "（第 2、4 行跟着页面正在放的）", en: "(lines 2 and 4 follow what the page plays)" },
    dev_src_suggestion: { zh: "（页面没在报告，第 2 行是它的建议）", en: "(no report from the page: line 2 is its suggestion)" },
    dev_error: { zh: "读不到盒子画面。", en: "Cannot read the box frame." },

    // inspector
    insp_h: { zh: "拆开看：它由哪些部分组成", en: "Inside: the parts it is made of" },
    st_live: { zh: "实时", en: "Live" }, st_precomputed: { zh: "预先算好", en: "Precomputed" },
    st_simulated: { zh: "模拟", en: "Simulated" }, st_not_connected: { zh: "未接", en: "Not connected" },
    plugins_error: { zh: "读不到组件列表。", en: "Cannot read the list of parts." },
    where_mac: { zh: "在 Mac 上", en: "on the Mac" }, where_colab: { zh: "在 Colab 上", en: "on Colab" },
    where_browser: { zh: "在浏览器里", en: "in the browser" }, where_board: { zh: "在开发板上", en: "on the board" },
    mixer_h: { zh: "分轨（stems）：这个版本的每一个文件", en: "Stems: every file in this version" },
    mixer_note: { zh: "“只听”可以单独听分离出来的人声、转换后的声音、钢琴和大提琴。", en: "Solo lets you hear the separated voice, a converted voice, or the piano and cello on their own." },
    mute: { zh: "静音", en: "Mute" }, solo: { zh: "只听", en: "Solo" },
    role_vocal: { zh: "人声", en: "voice" }, role_acc: { zh: "伴奏", en: "backing" }, role_layer: { zh: "叠加层", en: "layer" },
    role_stem: { zh: "分离轨", en: "stem" },
    mixer_empty: { zh: "这个版本没有文件。", en: "This version has no files." },
    tension_h: { zh: "张力（tension）和和弦", en: "Tension and chords" },
    tension_note: { zh: "张力：和声有多想往前走，0 到 1，由项目自己训练的和声模型（HMM）算出。", en: "Tension: how strongly the harmony pulls forward, 0 to 1, from the project's own trained harmony model (an HMM)." },
    tension_empty: { zh: "还没有和声分析。", en: "No harmony analysis yet." },
    api_h: { zh: "接口：可以嵌进别的个人助手", en: "Routes: can be built into another personal assistant" },
    api_empty: { zh: "读不到接口列表。", en: "Cannot read the list of routes." },
    srcs_h: { zh: "声音从哪里来", en: "Where the sound comes from" },
    srcs_song: { zh: "歌：{t}，{a}。许可 {l}。", en: "Song: {t}, {a}. Licence {l}." },
    srcs_models: { zh: "模型", en: "Models" },
    srcs_refs: { zh: "参考声音", en: "Reference voices" },
    srcs_notes: { zh: "说明", en: "Notes" },
    srcs_none: { zh: "（没有）", en: "(none)" },
    tab_parts: { zh: "组件", en: "Parts" }
  };

  function langFromSearch(search) {
    var m = /[?&]lang=([a-z]+)/.exec(String(search || ""));
    return m && m[1] === "en" ? "en" : "zh";
  }
  function t(key, vars, lang) {
    var e = DICT[key];
    if (!e) return key;
    var s = e[lang === "en" ? "en" : "zh"];
    if (vars) s = s.replace(/\{([a-z0-9_]+)\}/g, function (m, k) { return vars[k] === undefined || vars[k] === null ? "" : String(vars[k]); });
    return s;
  }
  var text = { DICT: DICT, t: t, langFromSearch: langFromSearch };
  DuetP.text = text;
  if (typeof module !== "undefined" && module.exports) module.exports = text;
})(typeof window !== "undefined" ? window : globalThis);

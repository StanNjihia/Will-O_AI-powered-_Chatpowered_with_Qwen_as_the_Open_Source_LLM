/*
 * Will-O widget — a floating launcher and chat panel for willowhealthmedia.org.
 *
 * Embed with one tag:
 *   <script src="/willo/willo-widget.js" defer
 *           data-api="https://api.willowhealthmedia.org"
 *           data-video-idle="/willo/will-o-still.mp4"
 *           data-video-hover="/willo/will-o-speaking.mp4"
 *           data-video-smile="/willo/will-o-smiling.mp4"></script>
 *
 * Design
 * ------
 * An Intercom-style launcher with two states. At rest the still loop plays
 * silently inside a circle, with the label always visible beneath it. On hover
 * — or keyboard focus, which gets the identical state — it cross-fades to the
 * speaking loop. Clicking opens the chat panel. Once an ordinary answer lands,
 * the panel avatar plays the smiling loop for one pass.
 *
 * The widget is deliberately DUMB. It sends a question and renders an answer.
 * It contains no guardrails, no prompt, no key, and no knowledge of what
 * Will-O may or may not say — all of that lives behind the API, because
 * anyone can call that endpoint directly without ever loading this file.
 * A check implemented here would be decoration.
 *
 * Bandwidth
 * ---------
 * Willow's readers are largely on Kenyan mobile data, where a megabyte is a
 * real cost to a real person. So:
 *   - nothing loads before the page itself has finished loading
 *   - the speaking loop is fetched only on first hover, and the smiling loop
 *     only when an answer lands; a reader who never opens the panel pays 53KB
 *   - no video at all on 2G, or when the reader has asked for data-saver, or
 *     when they prefer reduced motion
 * In each fallback case the circle shows a static mark, which is a complete
 * launcher in its own right.
 *
 * The shipped videos are cropped to the character and encoded as 256x256
 * squares by scripts/compress_videos.py — 6.63MB of source became 131KB.
 */

(function () {
  "use strict";

  var script = document.currentScript;
  var CONFIG = {
    // data-api is REQUIRED in production. The fallback is a local development
    // address, and a deploy that forgets the attribute fails closed -- the
    // launcher simply never appears, because /coverage is unreachable and the
    // visibility rule hides it. Safe, but indistinguishable from "the widget
    // is broken", so it says so in the console rather than failing mutely.
    api: (script && script.dataset.api) || "http://127.0.0.1:8079",
    // Three states: still at rest, speaking on hover, smiling after an answer.
    videoIdle: (script && script.dataset.videoIdle) || "",
    videoHover: (script && script.dataset.videoHover) || "",
    videoSmile: (script && script.dataset.videoSmile) || "",
    label: (script && script.dataset.label) || "Hello 👋, I'm Will-O, how can I help?",
    // The shipped videos are already cropped to the character, so no CSS crop
    // is needed. Doing it in the encode rather than in CSS means we stop
    // shipping pixels nobody sees: the source artwork is a wide illustrated
    // scene, and the launcher only ever shows the child. The knobs remain for
    // anyone dropping in an uncropped video.
    zoom: (script && script.dataset.videoZoom) || "1",
    focus: (script && script.dataset.videoFocus) || "50% 50%",
    // The wave is fixed copy rather than model-generated: the greeting is the
    // one message guaranteed to be safe for it, since nobody has said anything
    // yet. Every other emoji decision is the model's, under the rules in
    // willo/prompts/system.md — and those rules forbid emoji in refusals,
    // crisis responses, and anything to do with illness or death.
    greeting:
      (script && script.dataset.greeting) ||
      "Hello 👋, I'm Will-O, how can I be of help to you?",

    // Hide the launcher on a Willow article the index does not yet hold.
    //
    // ON by default. The newsroom's rule: Will-O does not appear on articles
    // it has no information about. The index is rebuilt overnight, so a piece
    // published this morning is invisible to it until tonight — and a bot
    // sitting on an article telling readers "Willow hasn't covered that" is
    // worse than no bot, because it is demonstrably false to someone looking
    // at the page.
    //
    // Costs one small request per article view. Set
    // data-hide-if-unindexed="false" to keep the launcher everywhere and let
    // Will-O explain its own freshness instead.
    hideIfUnindexed: !(script && script.dataset.hideIfUnindexed === "false"),

    // Newsroom test only (RUN-NEWSROOM-TEST.cmd, widget/newsroom.html): the
    // passcode the API asks for, the tester's name, and thumbs up/down under
    // each answer. All absent on willowhealthmedia.org.
    testerCode: (script && script.dataset.testerCode) || "",
    tester: (script && script.dataset.tester) || "",
    feedback: !!(script && script.dataset.feedback === "true")
  };

  // Headers for every API call: the tester passcode rides along when set.
  function apiHeaders(extra) {
    var h = extra || {};
    if (CONFIG.testerCode) h["X-Willo-Tester-Code"] = CONFIG.testerCode;
    return h;
  }

  if (!(script && script.dataset.api)) {
    // Not a hard failure: a developer serving both halves locally wants this
    // to just work. On willowhealthmedia.org it is a misconfigured embed.
    try {
      console.warn("Will-O: no data-api attribute on the script tag, falling " +
                   "back to " + CONFIG.api + ". Set data-api to the API origin " +
                   "(https://api.willowhealthmedia.org) or the widget will not " +
                   "appear.");
    } catch (e) {}
  }

  var MAX_CHARS = 1000; // mirrors the server cap, so the reader is told early

  /* ---------------------------------------------------------------------
   * Styles. Scoped under .willo- prefixes and injected once, so the widget
   * cannot inherit or leak page styles from whatever theme it lands in.
   * ------------------------------------------------------------------ */
  var CSS = `
  .willo-root{position:fixed;right:20px;bottom:20px;z-index:2147483000;
    font-family:Lato,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
    font-size:15px;line-height:1.5;color:#0b2237}
  .willo-root *{box-sizing:border-box}

  /* --- launcher --------------------------------------------------- */
  .willo-launcher{display:flex;flex-direction:column;align-items:center;gap:0;
    background:none;border:0;padding:0;cursor:pointer;
    -webkit-tap-highlight-color:transparent}
  .willo-disc{width:84px;height:84px;border-radius:50%;overflow:hidden;
    background:#0b2237;box-shadow:0 6px 20px rgba(11,34,55,.28);
    display:grid;place-items:center;position:relative;
    transition:transform .18s ease, box-shadow .18s ease}
  .willo-launcher:hover .willo-disc{transform:translateY(-2px);
    box-shadow:0 10px 26px rgba(11,34,55,.34)}
  .willo-launcher:focus-visible .willo-disc{outline:3px solid #21c7d6;
    outline-offset:3px}

  /* The hover video fades in ON TOP of the idle one, which stays fully opaque
     underneath. Cross-fading BOTH (idle out, hover in) leaves them each around
     50% opacity mid-transition, and whatever sits behind shows through — which
     is exactly how the fallback "W" flashed on every hover. One layer fading
     over an opaque one has no transparent moment. */
  .willo-disc video{position:absolute;inset:0;width:100%;height:100%;
    object-fit:cover;display:block;transition:opacity .22s ease;z-index:1;
    transform-origin:var(--willo-focus);transform:scale(var(--willo-zoom))}
  .willo-disc video.willo-hover-vid{opacity:0}
  .willo-launcher:hover .willo-disc video.willo-hover-vid,
  .willo-launcher:focus-visible .willo-disc video.willo-hover-vid{opacity:1}

  /* Fallback mark. Present from the start so a blocked or slow video shows a
     deliberate launcher rather than a black circle, and removed the moment a
     video is actually playing. Belt and braces with the opacity rule above:
     even if some future transition leaves a transparent frame, there is
     nothing behind the video to leak through. */
  .willo-mark{position:absolute;inset:0;display:grid;place-items:center;
    color:#fff;font-weight:700;font-size:30px;letter-spacing:.02em;z-index:0}
  .willo-disc.willo-has-video .willo-mark,
  .willo-head-disc.willo-has-video .willo-mark{display:none}

  /* ALWAYS VISIBLE, deliberately.
     An earlier version revealed the label only on hover, which is the usual
     pattern and wrong for this audience. A floating circle with no words
     assumes the reader already knows the convention; a reader with limited
     literacy, or simply one who has never used a chat widget, is left guessing
     what it does. The label is the only thing that says what this is, so it is
     not hidden behind an interaction. Hover still changes the video, which is
     the reward for reaching toward it. */
  .willo-bubble{margin-top:-8px;background:#fff;color:#0b2237;
    border:1px solid rgba(11,34,55,.14);border-radius:8px;
    padding:7px 14px;font-size:14px;font-weight:600;white-space:nowrap;
    box-shadow:0 3px 12px rgba(11,34,55,.14);pointer-events:none;
    transition:box-shadow .2s ease;position:relative;z-index:3}
  .willo-launcher:hover .willo-bubble,
  .willo-launcher:focus-visible .willo-bubble{
    box-shadow:0 5px 16px rgba(11,34,55,.22)}

  /* Attention dot, matching the reference screenshot. */
  .willo-dot{position:absolute;top:4px;right:4px;width:12px;height:12px;
    border-radius:50%;background:#ff6b5a;border:2px solid #fff;z-index:2}

  /* --- panel ------------------------------------------------------ */
  .willo-panel{position:fixed;right:20px;bottom:20px;width:380px;
    max-width:calc(100vw - 32px);height:560px;max-height:calc(100vh - 40px);
    background:#fff;border-radius:14px;overflow:hidden;display:none;
    flex-direction:column;box-shadow:0 18px 50px rgba(11,34,55,.28)}
  .willo-panel.willo-open{display:flex}

  .willo-head{background:#0b2237;color:#fff;padding:14px 16px;
    display:flex;align-items:center;gap:12px;flex:0 0 auto}
  .willo-head-disc{width:38px;height:38px;border-radius:50%;overflow:hidden;
    background:#16324b;display:grid;place-items:center;flex:0 0 auto;
    position:relative}
  /* Same one-layer-over-opaque rule as the launcher: the smile fades in on
     top, the resting face never goes transparent. */
  .willo-head-disc video{position:absolute;inset:0;width:100%;height:100%;
    object-fit:cover;transition:opacity .3s ease;
    transform-origin:var(--willo-focus);transform:scale(var(--willo-zoom))}
  .willo-head-disc video.willo-smile-vid{opacity:0}
  .willo-head-disc.willo-smiling video.willo-smile-vid{opacity:1}
  .willo-head h2{margin:0;font-size:15px;font-weight:700}
  .willo-head p{margin:1px 0 0;font-size:12px;opacity:.75;font-weight:400}
  .willo-close{margin-left:auto;background:none;border:0;color:#fff;
    font-size:22px;line-height:1;cursor:pointer;opacity:.8;padding:4px 6px}
  .willo-close:hover{opacity:1}

  .willo-log{flex:1 1 auto;overflow-y:auto;padding:16px;background:#f6f8fa}
  .willo-msg{margin-bottom:14px;max-width:88%}
  .willo-msg.willo-me{margin-left:auto}
  .willo-msg .willo-body{padding:10px 13px;border-radius:12px;
    white-space:pre-wrap;word-wrap:break-word}
  .willo-bot .willo-body{background:#fff;border:1px solid rgba(11,34,55,.1);
    border-bottom-left-radius:4px}
  .willo-me .willo-body{background:#0b2237;color:#fff;
    border-bottom-right-radius:4px}

  /* A crisis response must not look like an ordinary chat reply. */
  .willo-crisis .willo-body{background:#fff4f2;border:1px solid #ffb3a7;
    border-left:4px solid #ff6b5a}
  /* "We haven't covered that" is a real answer, styled as information. */
  .willo-nocover .willo-body{background:#fffdf2;border:1px solid #f0e0a8}

  .willo-cites{margin:8px 0 0;padding:0;list-style:none;font-size:13px}
  .willo-cites li{margin-top:5px}
  .willo-instead{margin-top:6px;font-size:12px;color:#5b6b75}
  .willo-instead a{color:#0e6f7a}
  .willo-group{margin:10px 0 0;font-size:11px;font-weight:700;letter-spacing:.04em;
    text-transform:uppercase;color:#5b6b75}
  .willo-fb{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-top:8px;
    font-size:12px;color:#5b6b75}
  .willo-fb-btn{border:1px solid #d5dde2;background:#fff;border-radius:14px;
    padding:2px 9px;cursor:pointer;font-size:14px;line-height:1.4}
  .willo-fb-btn.willo-fb-on{background:#e3f3f4;border-color:#0e6f7a}
  .willo-fb-text{flex-basis:100%;box-sizing:border-box;font:inherit;font-size:13px;
    padding:6px;border:1px solid #d5dde2;border-radius:8px;resize:vertical}
  .willo-fb-send{border:0;background:#0e6f7a;color:#fff;border-radius:8px;
    padding:4px 12px;cursor:pointer;font-size:12px}
  .willo-cites a{color:#0e6f7a;text-decoration:none;
    border-bottom:1px solid rgba(14,111,122,.3)}
  .willo-cites a:hover{border-bottom-color:#0e6f7a}
  .willo-cites .willo-kind{color:#5b7086;font-size:12px}

  /* A URL inside an answer. Matches the citation links, and wraps mid-URL:
     Willow's slugs run long and a phone panel is ~300px, so without this a
     single link pushes the whole bubble into a horizontal scroll. */
  .willo-inline-link{color:#0e6f7a;text-decoration:none;
    border-bottom:1px solid rgba(14,111,122,.3);
    overflow-wrap:anywhere;word-break:break-word}
  .willo-inline-link:hover{border-bottom-color:#0e6f7a}

  .willo-typing span{display:inline-block;width:6px;height:6px;margin-right:3px;
    border-radius:50%;background:#9aabbd;animation:willo-blink 1.2s infinite}
  .willo-typing span:nth-child(2){animation-delay:.2s}
  .willo-typing span:nth-child(3){animation-delay:.4s}
  @keyframes willo-blink{0%,80%,100%{opacity:.25}40%{opacity:1}}
  /* What the answer is doing while the reader waits: searching, writing,
     checking. Real stages from the server (/progress), not a timer. */
  /* Undoes the dot styling above, which applies to every span in the bubble:
     without this each letter was drawn as a 6px dot, one per line. */
  .willo-typing .willo-status{display:inline;width:auto;height:auto;margin:0 0 0 8px;
    border-radius:0;background:none;animation:none;opacity:1;
    color:#5b7086;font-size:13px}

  .willo-form{flex:0 0 auto;border-top:1px solid rgba(11,34,55,.1);
    padding:10px;display:flex;gap:8px;background:#fff}
  .willo-form textarea{flex:1 1 auto;resize:none;
    border:1px solid rgba(11,34,55,.18);border-radius:9px;padding:9px 11px;
    font:inherit;font-size:14px;max-height:110px;min-height:40px}
  .willo-form textarea:focus{outline:2px solid #21c7d6;outline-offset:-1px}

  /* Ghost suggestion.
     The reader's own typing always wins. The suggestion is greyed text lying
     OVER the empty input, and it is pointer-events:none, so tapping it does
     what tapping an input should do -- put a caret there and open the
     keyboard. An earlier version made the whole overlay a button; touching
     the box to type your own question fired the suggestion instead. Only the
     small accept chip takes a tap. */
  .willo-field{position:relative;flex:1 1 auto;display:flex}
  .willo-field textarea{width:100%}
  .willo-ghost{position:absolute;left:1px;top:1px;right:1px;bottom:1px;
    display:flex;align-items:center;gap:8px;
    padding:6px 8px 6px 11px;border-radius:8px;
    font:inherit;font-size:14px;line-height:1.25;color:#8294a5;
    overflow:hidden;
    pointer-events:none}          /* taps fall through to the textarea */
  /* The whole suggestion, not a stub. Its job is to show a reader where they
     could go next, and "Also: TB: We treat lungs, but leave..." told them
     nothing. A step smaller than the reader's own text and allowed to wrap to
     two lines (three on a phone, below), so a full headline fits; the box
     grows to hold it while a suggestion is showing (.has-ghost). */
  .willo-ghost-text{font-size:12.5px;line-height:1.3;white-space:normal;
    overflow:hidden;display:-webkit-box;-webkit-box-orient:vertical;
    -webkit-line-clamp:2;line-clamp:2}
  .willo-field.has-ghost textarea{min-height:52px}
  @media (max-width:480px){
    .willo-ghost-text{-webkit-line-clamp:3;line-clamp:3}
    .willo-field.has-ghost textarea{min-height:68px}
  }
  /* The only part that takes a pointer. Kept to a 44px tap target so it is
     usable with a thumb without covering the box the reader types in. */
  .willo-ghost-accept{margin-left:auto;flex:0 0 auto;pointer-events:auto;
    min-height:30px;min-width:44px;display:inline-flex;align-items:center;
    justify-content:center;gap:4px;cursor:pointer;
    font:inherit;font-size:10px;letter-spacing:.04em;text-transform:uppercase;
    font-weight:600;color:#54677a;background:#f2f6f9;
    border:1px solid rgba(11,34,55,.16);border-radius:5px;padding:2px 8px}
  .willo-ghost-accept:hover,.willo-ghost-accept:focus-visible{
    color:#0b2237;background:rgba(33,199,214,.16);
    border-color:rgba(33,199,214,.55);outline:none}
  .willo-send{flex:0 0 auto;background:#0b2237;color:#fff;border:0;
    border-radius:9px;padding:0 16px;font-weight:600;cursor:pointer}
  .willo-send:disabled{opacity:.45;cursor:default}

  .willo-foot{flex:0 0 auto;padding:7px 12px;font-size:11px;color:#6c7f92;
    background:#fff;border-top:1px solid rgba(11,34,55,.06);text-align:center}

  @media (max-width:480px){
    .willo-panel{right:8px;bottom:8px;width:calc(100vw - 16px);
      height:calc(100vh - 16px);border-radius:12px}
    .willo-root{right:14px;bottom:14px}
    .willo-disc{width:72px;height:72px}
    /* The label is always visible, which on a 375px phone means it sits over
       body copy for the whole visit. Trimmed rather than hidden: the reason it
       is always on — telling a reader what this is without assuming they know
       the convention — applies most on the devices most Kenyan readers use.
       Smaller, not absent. */
    .willo-bubble{font-size:13px;padding:6px 11px;
      max-width:calc(100vw - 40px);white-space:normal;text-align:center}
  }
  @media (prefers-reduced-motion:reduce){
    .willo-disc,.willo-launcher:hover .willo-disc{transition:none;transform:none}
    .willo-disc video,.willo-head-disc video{transition:none}
    .willo-bubble{transition:none}
    .willo-typing span{animation:none;opacity:.6}
  }`;

  /* ---------------------------------------------------------------------
   * Should we load the launcher video at all?
   * ------------------------------------------------------------------ */
  function videoIsWorthIt() {
    if (!CONFIG.videoIdle) return false;

    // A reader who has asked for less motion should not be shown a looping
    // face, however charming.
    var motion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)");
    if (motion && motion.matches) return false;

    // Respect the connection, but do not over-trust it.
    //
    // `effectiveType` is a rolling ESTIMATE from recent round-trip times, not
    // a property of the network. Testing this widget on an ordinary desktop
    // connection, it reported "3g" on one page load and "4g" on the next —
    // which meant the launcher silently fell back to a plain "W" on a machine
    // that could stream the video comfortably.
    //
    // So only the genuinely slow tiers are excluded. On 2g the video is a real
    // imposition; on 3g it is a judgement call, and getting it wrong leaves
    // readers looking at a letter instead of the newsroom's own artwork.
    var net = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
    if (net) {
      // saveData is an explicit request from the reader, not an estimate.
      if (net.saveData) return false;
      if (/^(slow-2g|2g)$/.test(net.effectiveType || "")) return false;
    }
    return true;
  }

  function canonicalUrl() {
    var og = document.querySelector('meta[property="og:url"]');
    if (og && og.content) return og.content;
    var link = document.querySelector('link[rel="canonical"]');
    if (link && link.href) return link.href;
    return location.origin + location.pathname;
  }

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }

  function makeVideo(src, preload) {
    var v = document.createElement("video");
    v.src = src;
    v.muted = true;          // required, or autoplay is blocked everywhere
    v.defaultMuted = true;
    v.loop = true;
    // autoplay is set ONLY for preload:"auto" videos. Setting it alongside
    // preload="none" silently defeats the lazy load — the browser fetches and
    // plays the file anyway, which measured as the hover video downloading in
    // full for every visitor. Deferred videos are started by hand instead.
    v.autoplay = preload !== "none";
    v.playsInline = true;    // iOS: without this it takes over the screen
    v.setAttribute("playsinline", "");
    v.setAttribute("aria-hidden", "true");  // decorative; the button is labelled
    v.setAttribute("tabindex", "-1");
    v.preload = preload || "auto";
    return v;
  }

  /* ---------------------------------------------------------------------
   * Build
   * ------------------------------------------------------------------ */
  function build() {
    var style = el("style");
    style.textContent = CSS;
    document.head.appendChild(style);

    var root = el("div", "willo-root");
    root.style.setProperty("--willo-zoom", CONFIG.zoom);
    root.style.setProperty("--willo-focus", CONFIG.focus);

    // --- launcher ---
    var launcher = el("button", "willo-launcher");
    launcher.type = "button";
    launcher.setAttribute("aria-label", "Open Will-O, the Willow Health Media guide");
    launcher.setAttribute("aria-expanded", "false");

    var disc = el("div", "willo-disc");
    // The static mark sits UNDERNEATH the videos rather than replacing them.
    // An earlier version tore the videos out of the DOM when play() rejected,
    // which fired spuriously on reload and made the failure permanent — a
    // rejected play() is usually recoverable on the next user gesture.
    disc.appendChild(el("span", "willo-mark", "W"));

    if (videoIsWorthIt()) {
      var idle = makeVideo(CONFIG.videoIdle, "auto");
      idle.className = "willo-idle-vid";
      // `playing` fires when frames are actually being rendered — not merely
      // when play() resolved. That is the honest signal that the mark is no
      // longer needed.
      idle.addEventListener("playing", function () {
        disc.classList.add("willo-has-video");
      });
      disc.appendChild(idle);

      // Hover state: the speaking loop. preload="none" so it costs nothing
      // until someone actually reaches for the launcher.
      if (CONFIG.videoHover) {
        var speaking = makeVideo(CONFIG.videoHover, "none");
        speaking.className = "willo-hover-vid";
        disc.appendChild(speaking);

        var primed = false;
        var wake = function () {
          if (!primed) { speaking.load(); primed = true; }
          // Restart each time so the greeting reads from its first frame
          // rather than wherever the loop happened to be.
          try { speaking.currentTime = 0; } catch (e) {}
          var p = speaking.play();
          if (p && p.catch) p.catch(function () {});
        };
        var rest = function () { speaking.pause(); };

        launcher.addEventListener("pointerenter", wake);
        launcher.addEventListener("pointerleave", rest);
        // Keyboard users get the same state as hover.
        launcher.addEventListener("focus", wake);
        launcher.addEventListener("blur", rest);
      }

      // Some browsers reject a muted autoplay on load and allow it after any
      // user gesture. Retry once on first interaction rather than giving up;
      // until then the mark shows through, which is a fine launcher.
      var attempt = idle.play();
      if (attempt && attempt.catch) {
        attempt.catch(function () {
          var retry = function () {
            var again = idle.play();
            if (again && again.catch) again.catch(function () {});
            document.removeEventListener("pointerdown", retry);
            launcher.removeEventListener("pointerenter", retry);
          };
          document.addEventListener("pointerdown", retry);
          launcher.addEventListener("pointerenter", retry);
        });
      }
    }
    disc.appendChild(el("span", "willo-dot"));

    launcher.appendChild(disc);
    launcher.appendChild(el("div", "willo-bubble", CONFIG.label));
    root.appendChild(launcher);

    // --- panel ---
    var panel = el("div", "willo-panel");
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-label", "Will-O");
    panel.setAttribute("aria-modal", "false");

    var head = el("div", "willo-head");
    var headDisc = el("div", "willo-head-disc");
    var headMark = el("span", "willo-mark", "W");
    headMark.style.fontSize = "16px";
    headDisc.appendChild(headMark);

    var smileVid = null;
    if (videoIsWorthIt()) {
      var headIdle = makeVideo(CONFIG.videoIdle, "auto");
      headIdle.className = "willo-idle-vid";
      headIdle.addEventListener("playing", function () {
        headDisc.classList.add("willo-has-video");
      });
      headDisc.appendChild(headIdle);

      // The smiling loop is only ever shown after an answer, so like the hover
      // video it is fetched lazily rather than on page load.
      if (CONFIG.videoSmile) {
        smileVid = makeVideo(CONFIG.videoSmile, "none");
        smileVid.className = "willo-smile-vid";
        headDisc.appendChild(smileVid);
      }
    }

    var headText = el("div");
    headText.appendChild(el("h2", null, "Will-O"));
    headText.appendChild(el("p", null, "A guide to Willow Health Media's reporting"));
    var close = el("button", "willo-close", "×");
    close.type = "button";
    close.setAttribute("aria-label", "Close Will-O");
    head.appendChild(headDisc);
    head.appendChild(headText);
    head.appendChild(close);

    var log = el("div", "willo-log");
    log.setAttribute("role", "log");
    log.setAttribute("aria-live", "polite");   // new answers are announced
    log.setAttribute("aria-atomic", "false");

    var form = el("form", "willo-form");
    var input = el("textarea");
    input.rows = 1;
    input.maxLength = MAX_CHARS;
    input.placeholder = "Ask about Willow's reporting…";
    input.setAttribute("aria-label", "Your question");
    var send = el("button", "willo-send", "Ask");
    send.type = "submit";

    var field = el("div", "willo-field");
    // A div, not a button: this layer is decoration the pointer passes
    // through. The chip inside it is the only thing that can be pressed.
    var ghost = el("div", "willo-ghost");
    ghost.style.display = "none";
    var ghostText = el("span", "willo-ghost-text");
    // The text is decoration; the button carries the same words in its
    // label, so a screen reader is told once rather than twice. Hiding the
    // whole overlay instead would hide the only control here.
    ghostText.setAttribute("aria-hidden", "true");
    var ghostAccept = el("button", "willo-ghost-accept");
    ghostAccept.type = "button";
    ghostAccept.tabIndex = -1;      // Tab already accepts; don't trap focus
    ghost.appendChild(ghostText);
    ghost.appendChild(ghostAccept);
    field.appendChild(input);
    field.appendChild(ghost);
    form.appendChild(field);
    form.appendChild(send);

    var foot = el("div", "willo-foot",
      "Will-O is an automated guide, not a clinician and not a journalist.");

    panel.appendChild(head);
    panel.appendChild(log);
    panel.appendChild(form);
    panel.appendChild(foot);

    root.appendChild(panel);
    document.body.appendChild(root);

    return { root: root, launcher: launcher, panel: panel, log: log,
             form: form, input: input, ghost: ghost, ghostText: ghostText,
             ghostAccept: ghostAccept, send: send, close: close,
             headDisc: headDisc, smileVid: smileVid };
  }

  /* ---------------------------------------------------------------------
   * Behaviour
   * ------------------------------------------------------------------ */
  function render(ui) {
    // The session id is server-issued and opaque. It lives in sessionStorage,
    // not localStorage, so it dies with the tab — matching the lifetime of the
    // server-side quote ledger it keys, and avoiding a persistent identifier
    // for a reader who never asked for one.
    var sessionId = null;
    try { sessionId = sessionStorage.getItem("willo_session"); } catch (e) {}
    // The conversation's memory, signed by the server and opaque here: sent
    // back with each question so a restarted server can carry on. Same tab
    // lifetime as the session id. See service/session_memory.py.
    var memory = null;
    try { memory = sessionStorage.getItem("willo_memory"); } catch (e) {}
    var greeted = false;
    var busy = false;

    function scroll() { ui.log.scrollTop = ui.log.scrollHeight; }

    // Put the reader's own question at the top of the panel and let them read
    // downward, rather than slamming to the bottom of the thread.
    //
    // Scrolling to the bottom is right while an answer is still arriving --
    // the reader is watching for it -- and wrong the moment it lands: a long
    // answer plus six citations is taller than the panel, so the bottom of the
    // thread is the END of the citation list, and the reader arrives at an
    // answer already scrolled past its own first line. Anchoring on the
    // question means reading starts where the reading starts.
    //
    // The browser clamps scrollTop to what is actually scrollable, so a short
    // answer simply sits where it is instead of being dragged upward.
    function scrollToQuestion(node) {
      if (!node) return scroll();
      ui.log.scrollTop = node.offsetTop - ui.log.offsetTop;
    }

    // Kinds after which it is appropriate for Will-O to smile.
    //
    // This list is short on purpose. Smiling after a crisis response would be
    // grotesque — the reader has just said they want to die and the face in
    // the corner beams at them. A refusal is milder but still wrong: declining
    // to discuss a source, or telling someone not to send documents, is not a
    // moment for warmth. "withheld" means the answer failed its own checks,
    // which is not something to look pleased about either.
    //
    // So: only ordinary answers, including an honest "we haven't covered that",
    // which is a helpful answer and can be delivered with a smile.
    var SMILE_AFTER = { generated: true, not_covered: true };
    var smileTimer = null;

    function acknowledge(kind) {
      if (!ui.smileVid || !SMILE_AFTER[kind]) return;

      clearTimeout(smileTimer);
      if (ui.smileVid.readyState === 0) ui.smileVid.load();
      try { ui.smileVid.currentTime = 0; } catch (e) {}
      var playing = ui.smileVid.play();
      if (playing && playing.catch) playing.catch(function () {});
      ui.headDisc.classList.add("willo-smiling");

      // One pass of the loop, then back to the resting face. Leaving it
      // smiling permanently would turn a reaction into a fixed expression.
      var ms = (ui.smileVid.duration && isFinite(ui.smileVid.duration))
        ? ui.smileVid.duration * 1000 : 5000;
      smileTimer = setTimeout(function () {
        ui.headDisc.classList.remove("willo-smiling");
        ui.smileVid.pause();
      }, ms);
    }

    // Only http(s) links are ever rendered.
    //
    // Citation URLs come from the server, which takes them from WordPress, so
    // in practice they are always https. But `a.href = url` on an attacker-
    // controlled value is a scripting vector -- a "javascript:" URL reaching
    // this function would become a clickable script. Defence in depth: the
    // widget does not need to trust that the index is clean.
    function safeUrl(url) {
      try {
        var parsed = new URL(url, location.href);
        return /^https?:$/.test(parsed.protocol) ? parsed.href : null;
      } catch (e) { return null; }
    }

    function prettyUrl(url) {
      try {
        var path = new URL(url).pathname.replace(/\/$/, "").split("/").pop() || url;
        return path.replace(/-/g, " ").replace(/\b\w/g, function (c) {
          return c.toUpperCase();
        });
      } catch (e) { return url; }
    }

    // Bare URLs in an answer are the link a reader most wants -- the source
    // for the sentence they just read -- and until now they rendered as
    // unclickable text while the citation list below carried the same URL as a
    // link. Built node by node rather than with innerHTML: the text is
    // model-written, so it is never allowed to become markup. safeUrl() keeps
    // the scheme to http/https, so a "javascript:" URL is left as plain text.
    var URL_RE = /(https?:\/\/[^\s<>()[\]"']+)/g;

    function linkedBody(text) {
      var body = el("div", "willo-body");
      var last = 0;
      String(text).replace(URL_RE, function (match, _g, offset) {
        if (offset > last) {
          body.appendChild(document.createTextNode(text.slice(last, offset)));
        }
        // Trailing punctuation is sentence furniture, not part of the URL.
        var url = match.replace(/[.,;:!?]+$/, "");
        var href = safeUrl(url);
        if (href) {
          var a = el("a", "willo-inline-link", url);
          a.href = href; a.target = "_blank"; a.rel = "noopener noreferrer";
          body.appendChild(a);
        } else {
          body.appendChild(document.createTextNode(url));
        }
        // Whatever punctuation was trimmed still belongs in the sentence.
        if (url.length < match.length) {
          body.appendChild(document.createTextNode(match.slice(url.length)));
        }
        last = offset + match.length;
        return match;
      });
      if (last < text.length) {
        body.appendChild(document.createTextNode(text.slice(last)));
      }
      return body;
    }

    function addMessage(text, who, extra) {
      var wrap = el("div", "willo-msg " + (who === "me" ? "willo-me" : "willo-bot"));
      if (extra && extra.kind === "crisis") wrap.classList.add("willo-crisis");
      if (extra && extra.kind === "not_covered") wrap.classList.add("willo-nocover");

      wrap.appendChild(who === "me" ? el("div", "willo-body", text)
                                    : linkedBody(text));

      // Citations are rendered by the widget from the URLs the server
      // returned, never parsed out of the answer text. The server has already
      // verified every one of these came from retrieved context.
      // Prefer `sources` ({url, title}) so a link carries the headline exactly
      // as it appears on the site. `citations` (bare URLs) is the fallback for
      // an older server, and prettyUrl() the fallback within that -- a slug
      // cannot be turned back into a headline, so it is a last resort, never
      // the intended label.
      var sources = (extra && extra.sources) || [];
      var links = sources.length
        ? sources
        : ((extra && extra.citations) || []).map(function (u) {
            return { url: u, title: "" };
          });
      var videos = (extra && extra.videos) || [];

      // A topic reading list ("Cholera in Nairobi"): each group under its
      // own heading -- Latest, then Related stories -- with the date, in
      // place of the plain citation list. See willo/topics.py.
      var groups = (extra && extra.groups) || [];
      if (groups.length) {
        groups.forEach(function (g) {
          if (!g || !g.items || !g.items.length) return;
          wrap.appendChild(el("div", "willo-group", g.label || ""));
          var glist = el("ul", "willo-cites");
          g.items.forEach(function (it) {
            var href = safeUrl(it && it.url);
            if (!href) return;
            var li = el("li");
            var a = el("a", null, (it && it.title) || prettyUrl(href));
            a.href = href; a.target = "_blank"; a.rel = "noopener noreferrer";
            li.appendChild(a);
            if (it.published) li.appendChild(el("span", "willo-kind", "  · " + it.published));
            glist.appendChild(li);
          });
          wrap.appendChild(glist);
        });
        ui.log.appendChild(wrap);
        scroll();
        return wrap;
      }

      if (links.length || videos.length) {
        var list = el("ul", "willo-cites");
        links.slice(0, 4).forEach(function (src) {
          var href = safeUrl(src && src.url);
          if (!href) return;
          var li = el("li");
          // Titles come from the index, not the model, but they are still
          // server-supplied text: el() sets textContent, never innerHTML.
          var label = (src && src.title) || prettyUrl(href);
          var a = el("a", null, label);
          a.href = href; a.target = "_blank"; a.rel = "noopener noreferrer";
          li.appendChild(a);
          list.appendChild(li);
        });
        videos.slice(0, 2).forEach(function (v) {
          var href = safeUrl(v.url);
          if (!href) return;
          var li = el("li");
          var a = el("a", null, v.article || "Watch on YouTube");
          a.href = href; a.target = "_blank"; a.rel = "noopener noreferrer";
          li.appendChild(a);
          li.appendChild(el("span", "willo-kind", "  · video"));
          list.appendChild(li);
        });
        wrap.appendChild(list);
      }
      ui.log.appendChild(wrap);
      scroll();
      return wrap;
    }

    // Newsroom test: rate this answer, and say what it should have said.
    // The rating is sent the moment it is clicked; a comment follows as a
    // second report with the same id, and the dashboard keeps the last.
    function addFeedback(wrap, question, data) {
      var id = "fb-" + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
      var bar = el("div", "willo-fb");
      var up = el("button", "willo-fb-btn", "👍");
      var down = el("button", "willo-fb-btn", "👎");
      up.type = "button";
      down.type = "button";
      up.setAttribute("aria-label", "Good answer");
      down.setAttribute("aria-label", "Needs work");
      var note = el("span", "willo-fb-note", "Was this right?");
      bar.appendChild(note);
      bar.appendChild(up);
      bar.appendChild(down);
      var rating = "";

      function send(comment) {
        return fetch(CONFIG.api.replace(/\/$/, "") + "/feedback", {
          method: "POST",
          headers: apiHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify({
            id: id, rating: rating, question: question,
            answer: (data && data.answer) || "", kind: (data && data.kind) || "",
            comment: comment || "", tester: CONFIG.tester,
            page_url: canonicalUrl() || "", session_id: sessionId
          })
        }).then(function (r) { return r.ok; })
          .catch(function () { return false; });
      }

      function choose(which) {
        rating = which;
        up.classList.toggle("willo-fb-on", which === "up");
        down.classList.toggle("willo-fb-on", which === "down");
        send("");
        if (bar.querySelector("textarea")) return;
        var box = el("textarea", "willo-fb-text");
        box.rows = 2;
        box.maxLength = 1000;
        box.placeholder = which === "down"
          ? "What was wrong, or what should Will-O have said?"
          : "Anything to add? (optional)";
        var go = el("button", "willo-fb-send", "Send");
        go.type = "button";
        go.addEventListener("click", function () {
          if (!box.value.trim()) return;
          go.disabled = true;
          send(box.value.trim()).then(function (ok) {
            box.remove();
            go.remove();
            note.textContent = ok ? "Thanks, noted for the team."
                                  : "Couldn't send that. Try again?";
          });
        });
        bar.appendChild(box);
        bar.appendChild(go);
        box.focus();
      }
      up.addEventListener("click", function () { choose("up"); });
      down.addEventListener("click", function () { choose("down"); });
      wrap.appendChild(bar);
    }

    // The status line under the dots. The answer still arrives whole and
    // checked; these only say which stage it has reached, so a 10-second
    // wait no longer looks frozen (2026-10-23).
    var STAGES = {
      searching: "Searching Willow's reporting…",
      writing: "Writing the answer…",
      checking: "Checking the answer against Willow's articles…"
    };

    function typing() {
      var wrap = el("div", "willo-msg willo-bot");
      var body = el("div", "willo-body willo-typing");
      body.appendChild(el("span"));
      body.appendChild(el("span"));
      body.appendChild(el("span"));
      var status = el("span", "willo-status", STAGES.searching);
      // Read once, not on every change: a screen reader announcing each
      // stage of every answer would be noise.
      status.setAttribute("aria-hidden", "true");
      body.appendChild(status);
      body.setAttribute("aria-label", "Will-O is looking that up");
      wrap.appendChild(body);
      ui.log.appendChild(wrap);
      scroll();
      wrap.setStage = function (stage) {
        if (STAGES[stage]) status.textContent = STAGES[stage];
      };
      return wrap;
    }

    // Asks the server which stage this question has reached, until stopped.
    // A failed poll is ignored: the status line is a courtesy, the answer
    // is what matters.
    function watchProgress(pending, progressId) {
      var stopped = false;
      var url = CONFIG.api.replace(/\/$/, "") + "/progress?id=" + progressId;
      var timer = setInterval(function () {
        fetch(url, { headers: apiHeaders() })
          .then(function (r) { return r.ok ? r.json() : null; })
          .then(function (d) { if (!stopped && d && d.stage) pending.setStage(d.stage); })
          .catch(function () {});
      }, 700);
      return function stop() { stopped = true; clearInterval(timer); };
    }

    /* -------------------------------------------------------------------
     * The waiting prompt
     *
     * A reader who has just been answered usually stops because they have run
     * out of questions, not out of interest. The server picks what to offer
     * (willo/suggest.py); this only shows it and gets out of the way.
     *
     * Two rules it must not break: it never covers text the reader has typed,
     * and accepting it shows the reader exactly the `label` they saw, while
     * an unedited label is sent as the server's `question`. The label is
     * written to be inviting ("Dig into Willow's latest piece?") and
     * retrieves nothing on its own.
     * ---------------------------------------------------------------- */
    var suggestion = null;

    function showSuggestion(next) {
      suggestion = (next && next.label && next.question) ? next : null;
      paintSuggestion();
    }

    // A device with no hover has no Tab key worth mentioning either, so the
    // chip names the gesture that device actually has.
    var TOUCH = (function () {
      try { return window.matchMedia("(hover: none)").matches; }
      catch (e) { return false; }
    }());

    function paintSuggestion() {
      var idle = ui.input.value.length === 0;
      var field = ui.ghost.parentNode;
      if (!suggestion || !idle || busy) {
        ui.ghost.style.display = "none";
        // Back to the normal one-line box as soon as the reader types.
        field.className = field.className.replace(/\s*has-ghost/g, "");
        ui.input.placeholder = "Ask about Willow's reporting…";
        return;
      }
      if (field.className.indexOf("has-ghost") < 0) field.className += " has-ghost";
      ui.ghostText.textContent = suggestion.label;
      ui.ghostAccept.textContent = TOUCH ? "Use" : "Tab";
      ui.ghostAccept.setAttribute(
        "aria-label", "Put this in the box: " + suggestion.label);
      ui.ghost.style.display = "flex";
      // Otherwise the real placeholder shows through under the ghost text.
      ui.input.placeholder = "";
    }

    /* Accepting FILLS THE BOX. It does not send.
     *
     * The suggestion is a starting point, not a decision: a reader who likes
     * the general direction usually wants to change a word -- a county, a
     * year, a name -- before asking. Sending on Tab took that away and made a
     * mistyped keystroke fire a question they never chose. The reader presses
     * Enter, the same as for anything else they type. */
    //
    // The box gets the words the reader SAW, never different ones: a ghost
    // that says one thing and fills in another reads as a bug. The server's
    // `question` is remembered and sent in its place only if the reader asks
    // the label unchanged (see submitQuestion); an edited label is the
    // reader's own question and goes as typed.
    var accepted = null;

    function acceptSuggestion() {
      if (!suggestion || busy) return;
      var text = suggestion.label;
      accepted = { label: text, question: suggestion.question };
      ui.input.value = text;
      // The suggestion is kept, not discarded. paintSuggestion() hides it
      // because the box now has text in it, and a reader who changes their
      // mind and clears the box gets the offer back rather than an empty
      // box and no way to recover what was there.
      paintSuggestion();
      ui.input.focus();
      // Caret at the end, so typing continues the question rather than
      // landing in the middle of it.
      try { ui.input.setSelectionRange(text.length, text.length); } catch (e) {}
      ui.input.style.height = "auto";
      ui.input.style.height = Math.min(ui.input.scrollHeight, 110) + "px";
    }

    // pointerdown covers mouse, pen and touch in one event, and fires before
    // focus moves -- so the tap cannot land in the textarea first and leave
    // the keyboard animating over a box the reader has to re-tap. click is
    // swallowed afterwards so a synthesised one cannot accept twice.
    ui.ghostAccept.addEventListener(
      ("onpointerdown" in window) ? "pointerdown" : "mousedown",
      function (e) {
        e.preventDefault();
        acceptSuggestion();
      });
    ui.ghostAccept.addEventListener("click", function (e) {
      e.preventDefault();
    });

    function fetchSuggestion(withSession) {
      var url = CONFIG.api.replace(/\/$/, "") + "/suggestion?page_url=" +
                encodeURIComponent(canonicalUrl() || "");
      // The session id travels in a header, never the URL: URLs are written
      // to access logs, and a logged session id is a resumable session.
      var headers = {};
      if (withSession && sessionId) headers["X-Willo-Session"] = sessionId;
      fetch(url, { headers: apiHeaders(headers) })
        .then(function (r) { return r.ok ? r.json() : null; })
        .then(function (data) {
          if (!data || !data.suggestion) return;
          // Only if the reader has not started typing in the meantime. This
          // arrives a couple of seconds late by design, and swapping text
          // under someone's cursor would be the one way a suggestion could
          // actually get in their way.
          if (ui.input.value) return;
          showSuggestion(data.suggestion);
        })
        // An empty input box is a working widget. A failure here is silent.
        .catch(function () {});
    }

    function open() {
      ui.panel.classList.add("willo-open");
      ui.launcher.style.display = "none";
      ui.launcher.setAttribute("aria-expanded", "true");
      if (!greeted) {
        addMessage(CONFIG.greeting, "bot");
        greeted = true;
        fetchSuggestion(false);
      }
      ui.input.focus();
    }

    function shut() {
      ui.panel.classList.remove("willo-open");
      ui.launcher.style.display = "";
      ui.launcher.setAttribute("aria-expanded", "false");
      ui.launcher.focus();
    }

    ui.launcher.addEventListener("click", open);
    ui.close.addEventListener("click", shut);
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && ui.panel.classList.contains("willo-open")) shut();
    });

    // Enter sends; Shift+Enter is a newline. Calls submitQuestion() directly
    // rather than going through requestSubmit(): routing the keyboard path
    // through a synthetic form event added a way for the two entry points to
    // diverge. One function, two callers.
    ui.input.addEventListener("keydown", function (e) {
      if ((e.key === "Enter" || e.keyCode === 13) && !e.shiftKey) {
        e.preventDefault();
        submitQuestion();
        return;
      }
      // Tab or Space fills the box, the way an editor completes a line.
      //
      // Only ever on an EMPTY box with a suggestion showing, which is what
      // keeps this from impeding anyone: the instant there is a character in
      // the box, Tab moves focus and Space types a space, exactly as they
      // would anywhere else. Space is here because a phone keyboard has a
      // spacebar and no Tab key, and a leading space in an empty question
      // was never going to be wanted.
      var accepts = (e.key === "Tab" || e.key === " " ||
                     e.key === "Spacebar" || e.keyCode === 32);
      if (accepts && !e.shiftKey && suggestion && !ui.input.value) {
        e.preventDefault();
        acceptSuggestion();
      }
    });
    ui.input.addEventListener("input", function () {
      ui.input.style.height = "auto";
      ui.input.style.height = Math.min(ui.input.scrollHeight, 110) + "px";
      // The reader's own words always win the box.
      paintSuggestion();
    });

    ui.form.addEventListener("submit", function (e) {
      e.preventDefault();
      submitQuestion();
    });

    // Set by "Search instead for ...": the next question is searched exactly
    // as typed, with no spelling correction.
    var exactNext = false;

    // Under an answer whose search was spelling-corrected: let the reader
    // overrule it, the way a search engine offers "Search instead for".
    function addSearchInstead(wrap, question, corrected) {
      var typed = Object.keys(corrected || {});
      if (!typed.length) return;
      var line = el("div", "willo-instead", "Search instead for ");
      var a = el("a", null, "“" + typed.join(", ") + "”");
      a.href = "#";
      a.addEventListener("click", function (e) {
        e.preventDefault();
        if (busy) return;
        exactNext = true;
        ui.input.value = question;
        submitQuestion();
      });
      line.appendChild(a);
      wrap.appendChild(line);
    }

    function submitQuestion() {
      if (busy) return;
      var question = ui.input.value.trim();
      if (!question) return;
      var exact = exactNext;
      exactNext = false;

      var askedNode = addMessage(question, "me");
      // An accepted suggestion asked as shown: the transcript keeps the
      // label, retrieval gets the question that names the piece.
      var sent = (accepted && question === accepted.label.trim())
        ? accepted.question : question;
      accepted = null;
      ui.input.value = "";
      ui.input.style.height = "auto";
      busy = true;
      ui.send.disabled = true;
      // The old offer is spent the moment it is asked, or the moment the
      // reader asks something else. Hidden now rather than on the response,
      // so a slow answer never leaves a stale prompt sitting in the box.
      showSuggestion(null);
      var pending = typing();
      var progressId = Math.random().toString(36).slice(2) + Date.now().toString(36);
      var stopProgress = watchProgress(pending, progressId);

      fetch(CONFIG.api.replace(/\/$/, "") + "/ask", {
        method: "POST",
        headers: apiHeaders({ "Content-Type": "application/json" }),
        // The page the reader is on travels with the question. It costs
        // nothing -- this request was happening anyway -- and it lets the
        // server avoid the worst answer Will-O can give: "Willow has not
        // covered that" about the article on the reader's screen, when the
        // piece was published since the last overnight index build.
        //
        // og:url is preferred over location.href because it is canonical:
        // it survives tracking parameters, AMP variants and trailing-slash
        // differences that would make an exact index lookup miss.
        body: JSON.stringify({
          question: sent,
          session_id: sessionId,
          page_url: canonicalUrl(),
          exact: exact,
          progress_id: progressId,
          memory: memory
        })
      })
        .then(function (r) {
          return r.json().then(function (data) {
            return { ok: r.ok, status: r.status, data: data };
          });
        })
        .then(function (res) {
          stopProgress();
          pending.remove();
          if (!res.ok) {
            // The server's own wording is used where it has one: it explains
            // rate limits and the daily cap better than a generic failure.
            addMessage(res.data.detail || "Something went wrong. Please try again.", "bot");
            scrollToQuestion(askedNode);
            return;
          }
          sessionId = res.data.session_id;
          try { sessionStorage.setItem("willo_session", sessionId); } catch (e) {}
          // Empty after a crisis reply: nothing of that turn is kept.
          memory = res.data.memory || null;
          try {
            if (memory) sessionStorage.setItem("willo_memory", memory);
            else sessionStorage.removeItem("willo_memory");
          } catch (e) {}
          var answered = addMessage(res.data.answer, "bot", res.data);
          if (CONFIG.feedback && res.data.kind !== "crisis") {
            addFeedback(answered, sent, res.data);
          }
          addSearchInstead(answered, sent, res.data.corrected);
          scrollToQuestion(askedNode);
          acknowledge(res.data.kind);
          // null after a crisis reply, deliberately -- see willo/suggest.py.
          showSuggestion(res.data.suggestion);
          // The offer above is code-written and instant. This asks the server
          // to say the same thing in better words, which costs a model call
          // (~2.5s) that the reader spends reading the answer instead of
          // waiting for it. If it never arrives, the plain wording stands.
          if (res.data.suggestion) fetchSuggestion(true);
        })
        .catch(function () {
          stopProgress();
          pending.remove();
          addMessage(
            "I can't reach my systems right now. Willow's reporting is all at " +
            "willowhealthmedia.org in the meantime.", "bot");
          scrollToQuestion(askedNode);
        })
        .then(function () {
          busy = false;
          ui.send.disabled = false;
          ui.input.focus();
          paintSuggestion();     // only now is the box idle again
        });
    }
  }

  function start() {
    if (!CONFIG.hideIfUnindexed) { render(build()); return; }

    // Ask before showing anything.
    //
    // Only ARTICLE pages are gated. On the homepage, a category listing or an
    // about page there is no "the piece I am reading" for Will-O to be wrong
    // about, so the launcher appears normally even though those URLs may not
    // be in the index.
    var url = canonicalUrl();
    var onArticle = !!document.querySelector(
      'meta[property="og:type"][content="article"]'
    );
    if (!onArticle) { render(build()); return; }

    fetch(CONFIG.api.replace(/\/$/, "") + "/coverage?url=" + encodeURIComponent(url),
          { headers: apiHeaders() })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        // Stay hidden when the index does not hold this article.
        if (data && data.indexed === false) return;
        render(build());
      })
      .catch(function () {
        // The check failed, so the API is unreachable -- which means /ask
        // would fail too and the launcher could only ever answer "I can't
        // reach my systems". Staying hidden is the same principle as the rule
        // above: do not appear where you cannot do the job. It self-heals as
        // soon as the service is back.
      });
  }

  // Never compete with the page for bandwidth. The launcher appears once the
  // article itself has loaded, which on a slow connection is the difference
  // between a widget and an obstruction.
  if (document.readyState === "complete") {
    start();
  } else {
    window.addEventListener("load", start);
  }
})();

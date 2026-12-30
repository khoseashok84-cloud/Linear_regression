"""Used car price predictor: Flask app for Render."""
import datetime
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)
model = joblib.load(Path(__file__).with_name("linear.pkl"))

# ---------------------------------------------------------------------------
# IMPORTANT: these text -> number codes must match the ones used in training.
# The pickle does not store them. The values below assume sklearn LabelEncoder
# (alphabetical order). Check them against your notebook.
# ---------------------------------------------------------------------------
CHOICES = {
    "Fuel_Type": {"CNG": 0, "Diesel": 1, "LPG": 2, "Petrol": 3},
    "Transmission": {"Automatic": 0, "Manual": 1},
    "Owner_Type": {"First": 0, "Fourth & Above": 1, "Second": 2, "Third": 3},
    # Fill these to get dropdowns, e.g. {"Audi": 0, "BMW": 1}.
    # While empty, the form asks for the numeric code instead.
    "Brand": {},
    "Model": {},
}

# name: (label, default, min, max, step)
NUMBERS = {
    "Brand": ("Brand code", 0, 0, 10000, 1),
    "Model": ("Model code", 0, 0, 100000, 1),
    "Year": ("Year", 2018, 1990, datetime.date.today().year + 1, 1),
    "Kilometers_Driven": ("Kilometers driven", 40000, 0, 1000000, 1),
    "Mileage": ("Mileage (kmpl)", 18, 0, 60, 0.01),
    "Engine": ("Engine (CC)", 1200, 500, 8000, 1),
    "Power": ("Power (bhp)", 85, 20, 700, 0.1),
    "Seats": ("Seats", 5, 2, 10, 1),
}

PAGE = r"""
{%- macro wheel(x) -%}
<circle cx="{{ x }}" cy="68" r="21" fill="#2a0a2e"/>
<g class="wheel">
<circle cx="{{ x }}" cy="68" r="18" fill="#17121c"/>
<circle cx="{{ x }}" cy="68" r="12" fill="url(#rim)"/>
<path d="M{{ x }} 57V79M{{ x - 10.5 }} 64.6L{{ x + 10.5 }} 71.4M{{ x - 6.5 }} 76.9L{{ x + 6.5 }} 59.1M{{ x - 10.5 }} 71.4L{{ x + 10.5 }} 64.6M{{ x - 6.5 }} 59.1L{{ x + 6.5 }} 76.9" stroke="#6b5b73" stroke-width="1.6"/>
<circle cx="{{ x }}" cy="68" r="4" fill="#ffd60a"/>
</g>
{%- endmacro -%}
{%- macro car(cls) -%}
<svg class="{{ cls }}" viewBox="0 0 240 92" role="img" aria-label="Sports car">
<ellipse cx="122" cy="86" rx="112" ry="5" fill="#2a0a2e" opacity=".25"/>
<path d="M7 66 C5 54 10 47 26 45 L58 40 C82 20 104 13 132 14 C158 15 174 25 191 39 C214 42 231 47 235 57 C238 64 235 70 228 71 L14 71 C10 71 8 69 7 66 Z" fill="url(#paint)"/>
<path d="M70 39 C88 24 104 19 123 19 L125 39 Z" fill="url(#glass)"/>
<path d="M131 19 C150 20 164 27 178 39 L133 39 Z" fill="url(#glass)"/>
<path d="M82 34 L101 22 M142 23 L156 35" stroke="#fff" stroke-width="2.5" stroke-linecap="round" opacity=".75"/>
<path d="M5 37 L34 36 L32 41 L17 42 L20 47 L12 48 Z" fill="#4a0e4e"/>
<path d="M20 49 C70 43 160 42 222 50" fill="none" stroke="#fff" stroke-width="2.5" stroke-linecap="round" opacity=".6"/>
<path d="M82 62 L162 62 L152 68 L90 68 Z" fill="#4a0e4e" opacity=".55"/>
<path d="M128 42 V61 M110 47 h10" stroke="#4a0e4e" stroke-width="1.5" stroke-linecap="round"/>
<path d="M214 48 C224 49 230 52 233 57 L219 56 Z" fill="#fff6a8"/>
<path d="M8 52 L19 51 L18 57 L7 58 Z" fill="#ff3b3b"/>
{{ wheel(58) }}{{ wheel(186) }}
</svg>
{%- endmacro -%}
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AutoValue | Car Price Predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
:root{--font:#4a0e4e;--pink:#ffc0d9}
body{font-family:Poppins,sans-serif;color:var(--font);min-height:100vh;overflow-x:hidden;
 background:var(--pink);padding:32px 16px 110px}
.blob{position:fixed;border-radius:50%;filter:blur(60px);opacity:.55;z-index:-1;animation:float 9s ease-in-out infinite}
.b1{width:280px;height:280px;background:#fff;top:-60px;left:-60px}
.b2{width:320px;height:320px;background:#ff8fc0;bottom:-90px;right:-80px;animation-delay:-4s}
@keyframes float{50%{transform:translate(50px,40px) scale(1.15)}}

#welcome{position:fixed;inset:0;z-index:10;display:grid;place-content:center;text-align:center;padding:24px;
 background:var(--pink);transition:opacity .7s,transform .7s,visibility .7s}
#welcome.hide{opacity:0;visibility:hidden;transform:scale(1.15)}
#welcome .car{animation:zoomIn 1s cubic-bezier(.2,1.6,.4,1) both}
#welcome h1{font-size:clamp(30px,7vw,54px)}
#welcome h1 span{display:inline-block;animation:drop .6s both}
#welcome p{opacity:.8;margin:8px 0 22px;animation:rise .8s .9s both}
#welcome input{animation:rise .8s 1.1s both;text-align:center;margin-bottom:14px}
#welcome button{animation:rise .8s 1.3s both}
@keyframes zoomIn{from{transform:scale(0) rotate(-40deg)}}
@keyframes drop{from{opacity:0;transform:translateY(-60px) rotate(12deg)}}
@keyframes rise{from{opacity:0;transform:translateY(30px)}}

main{max-width:760px;margin:auto}
header{text-align:center;margin-bottom:24px;animation:rise .8s both}
h2{font-size:clamp(26px,5vw,38px);font-weight:800;background:linear-gradient(90deg,#4a0e4e,#c2185b,#7b1fa2,#4a0e4e);
 background-size:300%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 6s linear infinite}
@keyframes shine{to{background-position:300%}}
#greet{min-height:24px;opacity:.85}
form{background:rgba(255,255,255,.6);border:1px solid #fff;backdrop-filter:blur(14px);
 border-radius:22px;padding:24px;display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}
label{font-size:13px;font-weight:600;display:block;animation:rise .6s both}
input,select{width:100%;margin-top:6px;padding:12px;border-radius:12px;border:1px solid #f48fb1;
 background:#fff;color:var(--font);font:inherit;transition:.25s}
input:focus,select:focus{outline:none;border-color:#c2185b;box-shadow:0 0 0 4px rgba(194,24,91,.2);transform:translateY(-2px)}
button{position:relative;overflow:hidden;border:0;border-radius:50px;padding:14px 34px;font:600 16px Poppins,sans-serif;
 cursor:pointer;color:#fff;background:linear-gradient(90deg,#c2185b,#7b1fa2);transition:transform .2s,box-shadow .2s}
button:hover{transform:translateY(-3px);box-shadow:0 10px 26px rgba(194,24,91,.4)}
button::after{content:"";position:absolute;top:0;left:-80%;width:50%;height:100%;transform:skewX(-20deg);
 background:rgba(255,255,255,.5);animation:sweep 2.8s infinite}
@keyframes sweep{60%,100%{left:140%}}
form button{grid-column:1/-1}
button.loading{animation:pulse .6s infinite alternate}
@keyframes pulse{to{transform:scale(.96);opacity:.7}}
#result{display:none;text-align:center;margin-top:24px;padding:26px;border-radius:22px;
 background:rgba(255,255,255,.75);border:2px solid #fff}
#result.show{display:block;animation:pop .6s cubic-bezier(.2,1.5,.4,1)}
#result.error{animation:shake .5s;background:#ffe3e3}
@keyframes pop{from{opacity:0;transform:scale(.6)}}
@keyframes shake{25%{transform:translateX(-12px)}75%{transform:translateX(12px)}}
#price{font-size:clamp(30px,7vw,48px);font-weight:800;color:#ad1457}
.road{position:fixed;left:0;right:0;bottom:0;height:54px;background:#3b0a3f}
.road::after{content:"";position:absolute;left:0;right:0;top:26px;height:3px;
 background:repeating-linear-gradient(90deg,#fde68a 0 30px,transparent 30px 60px);animation:lane .5s linear infinite}
@keyframes lane{to{transform:translateX(-60px)}}
#welcome .car{width:min(320px,82vw);margin:0 auto}
.logo{width:190px;animation:zoomIn 1s both}
.wheel{transform-box:fill-box;transform-origin:center;animation:spin .6s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.scene{position:relative;height:190px;margin-bottom:20px;border-radius:22px;overflow:hidden;border:3px solid #fff;
 background:linear-gradient(#ff9ec4,#ffe4ef)}
.scene>div{position:absolute}
.sun{width:46px;height:46px;border-radius:50%;background:#ffd60a;right:28px;top:18px;box-shadow:0 0 30px #ffd60a;animation:pulse 1.6s infinite alternate}
.cloud{width:80px;height:24px;border-radius:30px;background:#fff;left:100%;box-shadow:20px -10px 0 -2px #fff;animation:cloud 11s linear infinite}
.c1{top:30px}.c2{top:64px;animation-duration:17s;animation-delay:-8s}
@keyframes cloud{to{left:-120px}}
.city{left:0;right:0;bottom:42px;height:70px;opacity:.4;
 background:repeating-linear-gradient(90deg,#8e24aa 0 30px,transparent 30px 40px,#4a0e4e 40px 62px,transparent 62px 90px);
 clip-path:polygon(0 30%,15% 30%,15% 0,35% 0,35% 45%,55% 45%,55% 10%,75% 10%,75% 55%,100% 55%,100% 100%,0 100%);animation:city 3s linear infinite}
@keyframes city{to{background-position:-270px 0}}
.track{left:0;right:0;bottom:0;height:42px;background:repeating-linear-gradient(90deg,#fff 0 30px,transparent 30px 60px) 0 20px/60px 4px repeat-x,#5c3a5f;animation:track .35s linear infinite}
@keyframes track{to{background-position:-60px 20px}}
.hero{position:absolute;width:220px;left:calc(50% - 110px);bottom:10px;animation:bounce .35s ease-in-out infinite alternate}
@keyframes bounce{to{transform:translateY(-3px)}}
.speed{height:3px;width:55px;background:#fff;left:100%;animation:cloud .9s linear infinite}
.s1{top:105px}.s2{top:128px;animation-delay:-.3s}.s3{top:88px;animation-delay:-.6s}
.drive{position:fixed;bottom:10px;width:130px;z-index:2;animation:drive 6s linear infinite;pointer-events:none}
@keyframes drive{from{left:-140px}to{left:100%}}
#bye{font-weight:600;margin-top:8px}
#thanks{position:fixed;inset:0;z-index:6;display:grid;place-items:center;padding:20px;background:rgba(74,14,78,.35);visibility:hidden;opacity:0;transition:.4s}
#thanks.show{visibility:visible;opacity:1}
#thanks .card{background:#fff;border-radius:24px;padding:26px 36px;text-align:center;transform:scale(.5) rotate(-6deg);transition:.5s cubic-bezier(.2,1.6,.4,1)}
#thanks.show .card{transform:none}
#thanks .car{width:210px}
.bit{position:fixed;top:-12px;width:9px;height:14px;z-index:5;pointer-events:none;animation:fall linear forwards}
@keyframes fall{to{transform:translateY(105vh) rotate(720deg)}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<!-- Car colours, shared by every car on the page -->
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <defs>
    <linearGradient id="paint" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#ff5fa2"/><stop offset=".5" stop-color="#d5006d"/><stop offset="1" stop-color="#6a0dad"/>
    </linearGradient>
    <linearGradient id="glass" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#d6f4ff"/><stop offset="1" stop-color="#3b2a6b"/>
    </linearGradient>
    <radialGradient id="rim">
      <stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#b9afc4"/>
    </radialGradient>
  </defs>
</svg>
<div class="blob b1"></div><div class="blob b2"></div>

<section id="welcome">
  {{ car("car") }}
  <h1 id="title">Welcome!</h1>
  <p>Find out what your car is worth.</p>
  <input id="name" placeholder="Your name (optional)" maxlength="30">
  <button type="button" id="start">Let's start</button>
</section>

<main>
  <header>{{ car("logo") }}<h2>AutoValue Price Predictor</h2><p id="greet"></p></header>
  <div class="scene" aria-hidden="true">
<div class="sun"></div><div class="cloud c1"></div><div class="cloud c2"></div><div class="city"></div>
<div class="speed s1"></div><div class="speed s2"></div><div class="speed s3"></div>
<div class="track"></div>{{ car("hero") }}</div>
  <form id="form">
    {% for f in fields %}
    <label style="animation-delay:{{ loop.index0 * 0.07 }}s">{{ f.label }}
      {% if f.options %}
      <select name="{{ f.name }}">{% for o in f.options %}<option>{{ o }}</option>{% endfor %}</select>
      {% else %}
      <input type="number" name="{{ f.name }}" value="{{ f.default }}" min="{{ f.min }}" max="{{ f.max }}" step="{{ f.step }}" required>
      {% endif %}
    </label>
    {% endfor %}
    <button id="go">Predict price</button>
  </form>
  <div id="result" aria-live="polite"><p id="msg"></p><div id="price"></div><p id="bye"></p></div>
</main>
<div class="road"></div>{{ car("drive") }}
<div id="thanks" role="status"><div class="card">{{ car("car") }}<h3 id="thanksText">Thank you!</h3><p>Thanks for using AutoValue.</p></div></div>

<script>
const $ = id => document.getElementById(id);
let user = "";
$("title").innerHTML = [..."Welcome!"].map((c,i)=>`<span style="animation-delay:${.3+i*.07}s">${c}</span>`).join("");

function start(){
  const n = $("name").value.trim();
  user = n;
  $("welcome").classList.add("hide");
  const text = `Welcome${n ? ", " + n : ""}! Enter your car details below.`;
  let i = 0;
  const t = setInterval(()=>{ $("greet").textContent = text.slice(0, ++i); if(i >= text.length) clearInterval(t); }, 35);
}
$("start").onclick = start;
$("name").onkeydown = e => { if(e.key === "Enter") start(); };

function confetti(){
  const colors = ["#d5006d","#ff5fa2","#ffd60a","#7b1fa2","#fff"];
  for(let i=0;i<90;i++){
    const b = document.createElement("i");
    b.className = "bit";
    b.style.cssText = `left:${Math.random()*100}vw;background:${colors[i%5]};animation-duration:${1.5+Math.random()*2}s`;
    document.body.appendChild(b);
    setTimeout(()=>b.remove(), 3600);
  }
}
function countUp(target){
  const begin = performance.now();
  (function step(now){
    const p = Math.max(0, Math.min((now-begin)/1200, 1));
    $("price").textContent = "₹ " + Math.round(target*(1-Math.pow(1-p,3))).toLocaleString("en-IN");
    if(p < 1) requestAnimationFrame(step);
  })(begin);
}

$("form").onsubmit = async e => {
  e.preventDefault();
  const btn = $("go"), box = $("result");
  btn.classList.add("loading"); btn.textContent = "Calculating..."; btn.disabled = true;
  box.className = "";
  try{
    const r = await fetch("/predict", {method:"POST", body:new FormData(e.target)});
    const data = await r.json();
    if(!r.ok) throw new Error(data.error);
    void box.offsetWidth;
    box.className = "show";
    $("msg").textContent = "Estimated price";
    countUp(data.price);
    confetti();
    const thanks = `Thank you${user ? ", " + user : ""}!`;
    $("thanksText").textContent = thanks;
    $("bye").textContent = thanks + " We hope this estimate helps.";
    $("thanks").classList.add("show");
    setTimeout(()=>$("thanks").classList.remove("show"), 2600);
  }catch(err){
    void box.offsetWidth;
    box.className = "show error";
    $("msg").textContent = err.message || "Something went wrong. Please try again.";
    $("price").textContent = "";
    $("bye").textContent = "";
  }
  btn.classList.remove("loading"); btn.textContent = "Predict price"; btn.disabled = false;
  box.scrollIntoView({behavior:"smooth", block:"center"});
};
</script>
</body>
</html>"""


def form_fields():
    fields = []
    for name in model.feature_names_in_:
        if CHOICES.get(name):
            fields.append({"name": name, "label": name.replace("_", " "),
                           "options": list(CHOICES[name])})
        else:
            label, default, low, high, step = NUMBERS[name]
            fields.append({"name": name, "label": label, "default": default,
                           "min": low, "max": high, "step": step, "options": None})
    return fields


@app.route("/")
def home():
    return render_template_string(PAGE, fields=form_fields())


@app.route("/predict", methods=["POST"])
def predict():
    row = {}
    try:
        for name in model.feature_names_in_:
            raw = request.form[name]
            if CHOICES.get(name):
                row[name] = CHOICES[name][raw]
            else:
                value = float(raw)
                _, _, low, high, _ = NUMBERS[name]
                if not math.isfinite(value) or not low <= value <= high:
                    return jsonify(error=f"{name.replace('_', ' ')} must be between {low} and {high}."), 400
                row[name] = value
    except (KeyError, ValueError):
        return jsonify(error="Please fill in every field with a valid value."), 400

    price = float(model.predict(pd.DataFrame([row])).ravel()[0])
    if price <= 0:
        return jsonify(error="The model gave a negative price for these details, so no estimate is shown."), 422
    return jsonify(price=round(price))


if __name__ == "__main__":
    app.run(debug=True)
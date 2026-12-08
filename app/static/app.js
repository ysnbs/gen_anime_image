const $ = (id) => document.getElementById(id);
const MAX = 2147483647;
const rand = () => Math.floor(Math.random() * 100000);
const clamp = (v) => Math.min(Math.max(parseInt(v, 10) || 0, 0), MAX);
const gen = (seed) => `/generate?seed=${seed}`;

function draw(seed) {
  seed = clamp(seed);
  $("seed").value = seed;
  $("card-no").textContent = seed;
  $("preview").src = gen(seed);
  $("download").href = gen(seed);
  $("download").download = `character-${seed}.png`;
}

function fillGallery() {
  $("gallery").replaceChildren(...Array.from({ length: 8 }, () => {
    const seed = rand();
    const btn = document.createElement("button");
    btn.type = "button";
    btn.setAttribute("role", "listitem");
    btn.setAttribute("aria-label", `Use seed ${seed}`);
    btn.innerHTML = `<img class="pixel" src="${gen(seed)}" alt="" width="96" height="96">`;
    btn.onclick = () => draw(seed);
    return btn;
  }));
}

function mix() {
  const a = clamp($("seed-a").value), b = clamp($("seed-b").value), t = $("alpha").value;
  $("img-a").src = gen(a);
  $("img-b").src = gen(b);
  $("img-mix").src = `/mix?seed_a=${a}&seed_b=${b}&alpha=${t}`;
  $("alpha-out").textContent = `${Math.round(t * 100)}%`;
}

$("seed-form").onsubmit = (e) => { e.preventDefault(); draw($("seed").value); };
$("random").onclick = () => draw(rand());
$("reroll").onclick = fillGallery;
["seed-a", "seed-b", "alpha"].forEach((id) => $(id).addEventListener("input", mix));

draw($("seed").value);
fillGallery();
mix();

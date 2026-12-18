"use strict";

/* Interface web de l'assistant. Appelle l'API servie par la même origine.
   Règle de sécurité : tout texte venant de l'API (réponse du LLM, extraits du
   corpus) est inséré avec textContent, jamais comme HTML. */

const TEXTES = {
  fr: {
    slogan: "Votre assistant juridique bilingue",
    apropos: "À propos",
    placeholder: "Posez votre question juridique, en français ou en arabe…",
    titre1: "Assistant",
    titre3: "institutionnel",
    sousTitre:
      "Questions juridiques en français (codes belges) ou en arabe (statut personnel égyptien). Le système cite ses sources ou s'abstient.",
    poser: "Posez votre question",
    analyser: "Analyser",
    aide: "Ctrl + Entrée pour envoyer",
    exemples: "Exemples",
    avertissement:
      "Outil de démonstration construit sur des jeux de données publics : il ne remplace pas l'avis d'un professionnel du droit.",
    reponse: "Réponse",
    pasDeReponse: "Pas de réponse",
    erreur: "Erreur",
    confiance: "Confiance",
    seuil: (s, lg) =>
      s === null ? `jamais atteint (${lg})` : `seuil de réponse : ${s} (${lg})`,
    noteConfiance:
      "Probabilité estimée que les textes trouvés contiennent la réponse. Sous le seuil, le système ne répond pas.",
    sources: "Sources",
    trouves: "Ce que le système a trouvé",
    citee: "citée",
    texteComplet: "Afficher le texte complet",
    verification: (p) => `Vérification automatique : ${p} des affirmations sont soutenues par les articles cités.`,
    verificationPartielle: "Une partie de la réponse n'est pas confirmée par le vérificateur : lisez les sources avant de vous y fier.",
    masquer: "Masquer le texte complet",
    temps: (t, r, l) => `Temps : ${t} s (recherche ${r} s, modèle de langage ${l} s)`,
    chargement: "Analyse en cours…",
    chargementNote:
      "Recherche dans les textes, puis rédaction par le modèle : jusqu'à une minute sur l'offre gratuite.",
    erreurApi: "L'API ne répond pas. Vérifiez qu'elle est lancée.",
    demo: "Mode démonstration : réponse fictive, aucune requête envoyée.",
    langues: { fr: "français", ar: "arabe" },
    motifs: {
      confiance_insuffisante: [
        "Confiance insuffisante",
        (c, s) =>
          `La confiance dans les passages trouvés (${c}) est sous le seuil fixé pour cette langue (${s}). Le système préfère ne pas répondre ; voici ce qu'il a trouvé.`,
      ],
      information_absente: [
        "Information absente",
        () =>
          "D'après le modèle de langage, les passages les plus pertinents ne contiennent pas la réponse.",
      ],
      citations_invalides: [
        "Réponse sans source vérifiable",
        () =>
          "La réponse générée ne s'appuyait pas sur des sources vérifiables : elle n'est pas affichée.",
      ],
      llm_indisponible: [
        "Modèle de langage indisponible",
        () =>
          "Le quota gratuit du jour est atteint ou le service est en panne. Voici les passages trouvés.",
      ],
    },
    aproposHtml: [
      ["Ce que fait l'assistant", [
        "Il cherche les articles pertinents (recherche hybride sémantique et lexicale, puis reclassement), estime sa confiance, et ne fait rédiger une réponse que si cette confiance dépasse le seuil de la langue.",
        "Chaque réponse cite ses sources ; une réponse sans source vérifiable n'est pas affichée.",
      ]],
      ["Les textes", [
        "Français : 6 250 articles de 7 codes belges (jeu de données BSARD).",
        "Arabe : 125 extraits du droit égyptien du statut personnel (jeu de données EgyLaw-Squad).",
        "Ce sont des jeux de recherche figés : les textes peuvent ne pas être à jour.",
      ]],
      ["Limites connues", [
        "La recherche est nettement moins sûre en français qu'en arabe : le système s'y abstient souvent.",
        "Ne remplace pas l'avis d'un professionnel du droit.",
      ]],
      ["Vos données", [
        "Les questions qui passent le seuil sont envoyées à Gemini (Google). Toutes les questions sont enregistrées dans la base locale du projet pour mesurer le service.",
      ]],
    ],
    configuration: (m, s) => `Modèle : ${m}. Seuils : ${s}.`,
  },
  ar: {
    slogan: "مساعدك القانوني ثنائي اللغة",
    apropos: "حول",
    placeholder: "اطرح سؤالك القانوني بالعربية أو بالفرنسية…",
    titre1: "مساعد",
    titre3: "المؤسسي",
    sousTitre:
      "أسئلة قانونية بالفرنسية (القوانين البلجيكية) أو بالعربية (الأحوال الشخصية في مصر). يذكر النظام مصادره أو يمتنع عن الإجابة.",
    poser: "اطرح سؤالك",
    analyser: "تحليل",
    aide: "Ctrl + Enter للإرسال",
    exemples: "أمثلة",
    avertissement:
      "أداة تجريبية مبنية على مجموعات بيانات عامة: لا تغني عن استشارة مختص قانوني.",
    reponse: "الإجابة",
    pasDeReponse: "لا توجد إجابة",
    erreur: "خطأ",
    confiance: "الثقة",
    seuil: (s, lg) => (s === null ? `لا تُبلغ أبدًا (${lg})` : `عتبة الإجابة: ${s} (${lg})`),
    noteConfiance:
      "احتمال تقديري أن تحتوي النصوص التي عُثر عليها على الإجابة. تحت العتبة لا يجيب النظام.",
    sources: "المصادر",
    trouves: "ما وجده النظام",
    citee: "مُستشهد بها",
    texteComplet: "عرض النص كاملًا",
    verification: (p) => `تحقق آلي: ${p} من المعلومات تدعمها المواد المذكورة.`,
    verificationPartielle: "جزء من الإجابة لم يؤكده المدقق الآلي: اقرأ المصادر قبل الاعتماد عليها.",
    masquer: "إخفاء النص الكامل",
    temps: (t, r, l) => `المدة: ${t} ث (البحث ${r} ث، نموذج اللغة ${l} ث)`,
    chargement: "جارٍ التحليل…",
    chargementNote: "البحث في النصوص ثم صياغة الإجابة: قد يستغرق ذلك دقيقة في الخدمة المجانية.",
    erreurApi: "واجهة البرمجة لا تستجيب. تأكد من تشغيلها.",
    demo: "وضع العرض التجريبي: إجابة وهمية، لم يُرسَل أي طلب.",
    langues: { fr: "الفرنسية", ar: "العربية" },
    motifs: {
      confiance_insuffisante: [
        "ثقة غير كافية",
        (c, s) =>
          `الثقة في المقاطع التي عُثر عليها (${c}) أقل من العتبة المحددة لهذه اللغة (${s}). يفضّل النظام عدم الإجابة، وهذا ما وجده.`,
      ],
      information_absente: [
        "المعلومة غير موجودة",
        () => "بحسب نموذج اللغة، لا تحتوي المقاطع الأكثر صلة على الإجابة.",
      ],
      citations_invalides: [
        "إجابة بلا مصدر قابل للتحقق",
        () => "الإجابة المولَّدة لم تستند إلى مصادر قابلة للتحقق، لذلك لم تُعرض.",
      ],
      llm_indisponible: [
        "نموذج اللغة غير متاح",
        () => "بلغت الحصة المجانية اليومية حدّها أو الخدمة معطّلة. هذه هي المقاطع التي عُثر عليها.",
      ],
    },
    aproposHtml: [
      ["ماذا يفعل المساعد", [
        "يبحث عن المواد ذات الصلة (بحث هجين دلالي ومعجمي ثم إعادة ترتيب)، ويقدّر درجة ثقته، ولا يطلب صياغة إجابة إلا إذا تجاوزت الثقة عتبة اللغة.",
        "تذكر كل إجابة مصادرها، ولا تُعرض أي إجابة بلا مصدر قابل للتحقق.",
      ]],
      ["النصوص", [
        "الفرنسية: 6250 مادة من 7 قوانين بلجيكية (مجموعة بيانات BSARD).",
        "العربية: 125 مقتطفًا من قانون الأحوال الشخصية المصري (مجموعة بيانات EgyLaw-Squad).",
        "هذه مجموعات بحثية ثابتة: قد لا تكون النصوص محدّثة.",
      ]],
      ["حدود معروفة", [
        "البحث أقل موثوقية بكثير بالفرنسية منه بالعربية، لذا يمتنع النظام كثيرًا عن الإجابة بالفرنسية.",
        "لا يغني عن استشارة مختص قانوني.",
      ]],
      ["بياناتك", [
        "تُرسَل الأسئلة التي تتجاوز العتبة إلى Gemini (Google)، وتُحفظ جميع الأسئلة في قاعدة البيانات المحلية للمشروع لقياس أداء الخدمة.",
      ]],
    ],
    configuration: (m, s) => `النموذج: ${m}. العتبات: ${s}.`,
  },
};

const ICONES = {
  maison: '<path d="M3 11 12 4l9 7"/><path d="M5 10v10h14V10"/><path d="M10 20v-6h4v6"/>',
  identite: '<rect x="3" y="5" width="18" height="14" rx="2.5"/><circle cx="9" cy="11" r="2.2"/><path d="M5.8 16.2a3.4 3.4 0 0 1 6.4 0M14.5 10h4M14.5 13.5h3"/>',
  chevron: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  famille: '<circle cx="7" cy="6" r="2.2"/><circle cx="17" cy="6" r="2.2"/><circle cx="12" cy="11" r="1.8"/><path d="M4 20v-6a3 3 0 0 1 6 0v6M14 20v-6a3 3 0 0 1 6 0v6M10.5 20v-4a1.5 1.5 0 0 1 3 0v4"/>',
  document: '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4M9 12h6M9 16h6"/>',
};

// Exemples choisis pour passer le seuil de confiance (mesuré, sans appel au LLM)
const EXEMPLES = [
  ["maison", "Le bailleur peut-il exiger une garantie locative de plus de deux mois de loyer ?"],
  ["famille", "ما هي مدة حضانة الصغير؟"],
  ["identite", "Quelles sont les conditions pour acquérir la nationalité belge par déclaration ?"],
  ["document", "هل يجوز للزوجة طلب التطليق للضرر؟"],
];

const DEMO = {
  repondu: {
    statut: "repondu",
    langue: "fr",
    reponse:
      "Non. La garantie locative constituée sur un compte bloqué ne peut excéder un montant équivalent à deux mois de loyer [bsard:648].",
    confiance: 0.958,
    seuil: 0.728,
    sources: [
      { doc_id: "bsard:648", titre: "Art. 248, Code Bruxellois du Logement (exemple)", extrait: "Extrait fictif pour la démonstration.", citee: true },
      { doc_id: "bsard:649", titre: "Art. 249, Code Bruxellois du Logement (exemple)", extrait: "Extrait fictif pour la démonstration.", citee: false },
    ],
    faithfulness: 1,
    latence_ms: { recherche: 3900, llm: 24000, total: 27900 },
  },
  abstention: {
    statut: "abstention",
    langue: "ar",
    motif: "confiance_insuffisante",
    explication: "",
    confiance: 0.41,
    seuil: 0.879,
    meilleurs_passages: [
      { doc_id: "egylaw:demo", titre: "", extrait: "مقتطف وهمي لأغراض العرض.", citee: false },
    ],
    latence_ms: { recherche: 300, llm: 0, total: 300 },
  },
};

let langue = "fr";
let sante = null;

const $ = (id) => document.getElementById(id);
const t = () => TEXTES[langue];

function el(tag, attrs = {}, ...enfants) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const e of enfants) n.append(e instanceof Node ? e : document.createTextNode(e));
  return n;
}

function icone(nom, classe) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.7");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("class", classe);
  svg.innerHTML = ICONES[nom] ?? '<path d="m9 6 6 6-6 6"/>'; // constantes internes uniquement
  return svg;
}

const pourcent = (x) =>
  new Intl.NumberFormat(langue === "ar" ? "ar-EG" : "fr-FR", {
    style: "percent",
    maximumFractionDigits: 0,
  }).format(x);
const secondes = (ms) =>
  new Intl.NumberFormat(langue === "ar" ? "ar-EG" : "fr-FR", {
    maximumFractionDigits: 1,
    minimumFractionDigits: 1,
  }).format(ms / 1000);
const seuilLisible = (s) => (s === null || s === undefined || s > 1 ? null : s);

/* --- Langue de l'interface ------------------------------------------------- */

function appliquerLangue(lg) {
  langue = lg;
  document.documentElement.lang = lg;
  document.documentElement.dir = lg === "ar" ? "rtl" : "ltr";
  $("langue-code").textContent = lg.toUpperCase();
  for (const n of document.querySelectorAll("[data-i18n]")) {
    n.textContent = t()[n.dataset.i18n];
  }
  $("champ").placeholder = t().placeholder;
  try {
    localStorage.setItem("rag-langue", lg);
  } catch {
    /* stockage indisponible : sans conséquence */
  }
  if (dernierResultat) afficher(dernierResultat, dernierDemo);
}

/* --- Exemples --------------------------------------------------------------- */

function afficherExemples() {
  const liste = $("exemples");
  for (const [ic, q] of EXEMPLES) {
    const dir = /[\u0600-\u06FF]/.test(q) ? "rtl" : "ltr";
    liste.append(
      el(
        "button",
        { class: "exemple", type: "button", dir, onclick: () => poser(q) },
        icone(ic, "icone"),
        el("span", {}, q),
        icone("chevron", "chevron"),
      ),
    );
  }
}

/* --- Appel à l'API ---------------------------------------------------------- */

let dernierResultat = null;
let dernierDemo = false;

async function poser(question) {
  $("champ").value = question;
  question = question.trim();
  if (question.length < 3) return;
  const bouton = $("envoyer");
  bouton.disabled = true;
  const debut = performance.now();
  const zone = $("resultat");
  const compteur = el("span", {}, "");
  zone.replaceChildren(
    el(
      "div",
      { class: "carte" },
      el(
        "div",
        { class: "chargement" },
        el("div", { class: "rotor", "aria-hidden": "true" }),
        el("div", {}, el("strong", {}, t().chargement, " ", compteur), el("p", { class: "confiance-note" }, t().chargementNote)),
      ),
    ),
  );
  zone.scrollIntoView({ behavior: "smooth", block: "nearest" });
  const minuterie = setInterval(() => {
    compteur.textContent = `${Math.round((performance.now() - debut) / 1000)} s`;
  }, 1000);
  try {
    const r = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    afficher(await r.json(), false);
  } catch (e) {
    dernierResultat = null;
    zone.replaceChildren(
      el("div", { class: "carte" }, el("span", { class: "statut err" }, t().erreur), el("p", { class: "explication" }, `${t().erreurApi} (${e.message})`)),
    );
  } finally {
    clearInterval(minuterie);
    bouton.disabled = false;
  }
}

/* --- Affichage du résultat -------------------------------------------------- */

function texteAvecCitations(reponse, sources) {
  // [bsard:1010] → bouton [1] qui renvoie à la source ; le reste en texte brut
  const numeros = new Map(sources.map((s, i) => [s.doc_id.toLowerCase(), i + 1]));
  const p = el("p", { class: "reponse-texte" });
  let dernier = 0;
  for (const m of reponse.matchAll(/\[([^\[\]]+)\]/g)) {
    const ids = m[1].split(/[,;]/).map((x) => x.trim().toLowerCase());
    if (!ids.every((x) => numeros.has(x))) continue;
    p.append(reponse.slice(dernier, m.index));
    for (const id of ids) {
      const n = numeros.get(id);
      p.append(el("button", { class: "cite", type: "button", title: id, onclick: () => montrerSource(n) }, String(n)));
    }
    dernier = m.index + m[0].length;
  }
  p.append(reponse.slice(dernier));
  return p;
}

function montrerSource(n) {
  const d = document.getElementById(`source-${n}`);
  if (!d) return;
  d.open = true;
  d.scrollIntoView({ behavior: "smooth", block: "center" });
  d.classList.add("surligne");
  setTimeout(() => d.classList.remove("surligne"), 1600);
}

function jauge(r) {
  const repond = r.statut === "repondu";
  const s = seuilLisible(r.seuil);
  const remplie = el("div", { class: `jauge-remplie ${repond ? "ok" : "abst"}` });
  remplie.style.width = `${Math.max(0, Math.min(1, r.confiance)) * 100}%`;
  const barre = el("div", { class: "jauge", role: "meter", "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(Math.round(r.confiance * 100)), "aria-label": t().confiance }, remplie);
  if (s !== null) {
    const marque = el("div", { class: "jauge-seuil", title: pourcent(s) });
    marque.style.insetInlineStart = `calc(${s * 100}% - 1px)`;
    barre.append(marque);
  }
  return el(
    "div",
    { class: "confiance" },
    el(
      "div",
      { class: "confiance-ligne" },
      el("span", {}, el("span", { class: "confiance-libelle" }, `${t().confiance} `), el("span", { class: "confiance-valeur" }, pourcent(r.confiance))),
      el("span", { class: "confiance-libelle" }, t().seuil(s === null ? null : pourcent(s), t().langues[r.langue] ?? r.langue)),
    ),
    barre,
    el("p", { class: "confiance-note" }, t().noteConfiance),
  );
}

function verification(f) {
  if (f === null || f === undefined) return "";
  const complete = f >= 1;
  return el(
    "div",
    { class: `verification ${complete ? "ok" : "abst"}` },
    el("p", {}, t().verification(pourcent(f))),
    complete ? "" : el("p", { class: "confiance-note" }, t().verificationPartielle),
  );
}

function listeSources(sources, titre, dirTexte, demo) {
  const bloc = el("div", {}, el("h3", { class: "sources-titre" }, titre));
  sources.forEach((s, i) => {
    const n = i + 1;
    const corps = el("div", { class: "source-corps", dir: dirTexte }, el("p", {}, s.extrait));
    if (!demo) {
      const complet = el("p", { hidden: "" });
      const bouton = el("button", { class: "bouton-texte", type: "button" }, t().texteComplet);
      bouton.addEventListener("click", async () => {
        if (complet.hidden && !complet.textContent) {
          try {
            const r = await fetch(`/documents/${encodeURIComponent(s.doc_id)}`);
            complet.textContent = r.ok ? (await r.json()).texte : `HTTP ${r.status}`;
          } catch (e) {
            complet.textContent = e.message;
          }
        }
        complet.hidden = !complet.hidden;
        bouton.textContent = complet.hidden ? t().texteComplet : t().masquer;
      });
      corps.append(complet, bouton);
    }
    const resume = el("summary", {}, el("span", { class: "num" }, String(n)), el("span", { class: "titre", dir: "auto" }, s.titre || s.doc_id));
    if (s.citee) resume.append(el("span", { class: "etiquette" }, t().citee));
    bloc.append(el("details", { class: "source", id: `source-${n}` }, resume, corps));
  });
  return bloc;
}

function afficher(r, demo) {
  dernierResultat = r;
  dernierDemo = demo;
  const dirTexte = r.langue === "ar" ? "rtl" : "ltr";
  const carte = el("div", { class: "carte" });
  if (demo) carte.append(el("p", { class: "demo" }, t().demo));
  if (r.statut === "repondu") {
    carte.append(
      el("span", { class: "statut ok" }, t().reponse),
      el("div", { dir: dirTexte }, texteAvecCitations(r.reponse, r.sources)),
      verification(r.faithfulness),
      jauge(r),
      listeSources(r.sources, t().sources, dirTexte, demo),
    );
  } else {
    const [titre, explication] = t().motifs[r.motif] ?? [r.motif, () => r.explication];
    const s = seuilLisible(r.seuil);
    carte.append(
      el("span", { class: "statut abst" }, `${t().pasDeReponse} — ${titre}`),
      el("p", { class: "explication" }, explication(pourcent(r.confiance), s === null ? "—" : pourcent(s))),
      jauge(r),
      listeSources(r.meilleurs_passages, t().trouves, dirTexte, demo),
    );
  }
  const l = r.latence_ms;
  carte.append(el("p", { class: "latence" }, t().temps(secondes(l.total), secondes(l.recherche), secondes(l.llm))));
  $("resultat").replaceChildren(carte);
}

/* --- À propos --------------------------------------------------------------- */

function ouvrirApropos() {
  const contenu = $("apropos-contenu");
  contenu.replaceChildren();
  for (const [titre, paragraphes] of t().aproposHtml) {
    contenu.append(el("h3", {}, titre), el("ul", {}, ...paragraphes.map((p) => el("li", {}, p))));
  }
  if (sante) {
    const seuils = Object.entries(sante.seuils)
      .map(([lg, s]) => `${t().langues[lg] ?? lg} ${s === null ? "—" : pourcent(s)}`)
      .join(", ");
    contenu.append(el("p", {}, t().configuration(sante.modele_llm, seuils)));
  }
  $("apropos").showModal();
}

/* --- Démarrage -------------------------------------------------------------- */

function langueInitiale() {
  const demande = new URLSearchParams(location.search).get("lang");
  if (demande === "fr" || demande === "ar") return demande; // lien partageable
  try {
    const memo = localStorage.getItem("rag-langue");
    if (memo === "fr" || memo === "ar") return memo;
  } catch {
    /* stockage indisponible */
  }
  return (navigator.language || "fr").startsWith("ar") ? "ar" : "fr";
}

document.addEventListener("DOMContentLoaded", () => {
  appliquerLangue(langueInitiale());
  afficherExemples();
  $("langue").addEventListener("click", () => appliquerLangue(langue === "fr" ? "ar" : "fr"));
  $("ouvrir-apropos").addEventListener("click", ouvrirApropos);
  $("formulaire").addEventListener("submit", (e) => {
    e.preventDefault();
    poser($("champ").value);
  });
  $("champ").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      poser($("champ").value);
    }
  });
  $("champ").addEventListener("input", (e) => {
    e.target.style.height = "auto";
    e.target.style.height = `${e.target.scrollHeight}px`;
  });
  fetch("/sante")
    .then((r) => (r.ok ? r.json() : null))
    .then((j) => (sante = j))
    .catch(() => {});
  const demo = new URLSearchParams(location.search).get("demo");
  if (demo && DEMO[demo]) afficher(DEMO[demo], true);
});

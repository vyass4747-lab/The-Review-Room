import { useEffect, useMemo, useRef, useState } from "react";
import "./App.css";

const API_URL =
  import.meta.env.VITE_API_URL ||
  "http://127.0.0.1:8000";

const API_URLS = [
  API_URL,
  "http://127.0.0.1:8001",
].filter(
  (url, index, urls) =>
    urls.indexOf(url) === index
);

const NAV_ITEMS = [
  { id: "overview", icon: "grid", label: "Overview" },
  { id: "sentiment", icon: "chart", label: "Sentiment" },
  { id: "platforms", icon: "globe", label: "Platforms" },
  { id: "features", icon: "layers", label: "Feature intelligence" },
  { id: "pros-cons", icon: "activity", label: "Pros & cons" },
  { id: "voice", icon: "message", label: "Customer voice" },
  { id: "social", icon: "globe", label: "Social media" },
  { id: "verdict", icon: "sparkles", label: "AI verdict" },
  { id: "reviews", icon: "search", label: "Review explorer" },
];

const SENTIMENTS = [
  {
    key: "positive",
    label: "Positive",
    color: "#438568",
  },
  {
    key: "negative",
    label: "Negative",
    color: "#c96e65",
  },
  {
    key: "neutral",
    label: "Neutral",
    color: "#92988f",
  },
  {
    key: "mixed",
    label: "Mixed",
    color: "#c69b51",
  },
];


function Icon({ name, size = 20 }) {

  const paths = {

    grid: (
      <>
        <rect x="3" y="3" width="7" height="7" rx="1" />
        <rect x="14" y="3" width="7" height="7" rx="1" />
        <rect x="3" y="14" width="7" height="7" rx="1" />
        <rect x="14" y="14" width="7" height="7" rx="1" />
      </>
    ),

    chart: (
      <>
        <path d="M3 3v18h18" />
        <path d="M8 16v-4m5 4V8m5 8V5" />
      </>
    ),

    globe: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M3 12h18M12 3a14 14 0 0 1 0 18 14 14 0 0 1 0-18" />
      </>
    ),

    layers: (
      <>
        <path d="m12 3 9 5-9 5-9-5 9-5Z" />
        <path d="m3 12 9 5 9-5M3 16l9 5 9-5" />
      </>
    ),

    activity: (
      <path d="M3 12h4l3-8 4 16 3-8h4" />
    ),

    message: (
      <path d="M21 11.5a8.5 8.5 0 0 1-8.5 8.5 9 9 0 0 1-4-.9L3 21l1.9-5.5a9 9 0 0 1-.9-4A8.5 8.5 0 0 1 12.5 3 8.5 8.5 0 0 1 21 11.5Z" />
    ),

    sparkles: (
      <path d="m12 3 1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3ZM5 15l1 3 3 1-3 1-1 3-1-3-3-1 3-1 1-3ZM19 13l.8 2.2L22 16l-2.2.8L19 19l-.8-2.2L16 16l2.2-.8L19 13Z" />
    ),

    link: (
      <>
        <path d="M10 13a5 5 0 0 0 7.1.1l2-2a5 5 0 0 0-7.1-7.1l-1.1 1.1" />
        <path d="M14 11a5 5 0 0 0-7.1-.1l-2 2A5 5 0 0 0 12 20l1.1-1.1" />
      </>
    ),

    search: (
      <>
        <circle cx="11" cy="11" r="7" />
        <path d="m20 20-4-4" />
      </>
    ),

    menu: <path d="M4 6h16M4 12h16M4 18h16" />,

    close: <path d="m6 6 12 12M18 6 6 18" />,

    arrow: <path d="M4 12h15m-6-6 6 6-6 6" />,

    download: (
      <path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4" />
    ),

    refresh: (
      <path d="M20 11a8 8 0 1 0-2 6m2-6V5m0 6h-6" />
    ),

    check: <path d="m5 12 4 4L19 6" />,

    alert: (
      <>
        <path d="M12 3 2.5 20h19L12 3Z" />
        <path d="M12 9v4m0 3v1" />
      </>
    ),

    package: (
      <path d="m12 3 9 5-9 5-9-5 9-5Zm-9 5v8l9 5 9-5V8m-9 5v8" />
    ),

    star: (
      <path d="m12 3 2.8 5.7 6.2.9-4.5 4.4 1.1 6.2L12 17.3l-5.6 2.9 1.1-6.2L3 9.6l6.2-.9L12 3Z" />
    ),

    shield: (
      <>
        <path d="M12 3 5 6v5c0 5 3 8 7 10 4-2 7-5 7-10V6l-7-3Z" />
        <path d="m9 12 2 2 4-4" />
      </>
    ),

    trending: (
      <path d="m3 17 6-6 4 4 7-8m-5 0h5v5" />
    ),

    users: (
      <>
        <circle cx="9" cy="8" r="3" />
        <path d="M3 20v-2a6 6 0 0 1 12 0v2M16 5a3 3 0 0 1 0 6m2 3a5 5 0 0 1 3 5v1" />
      </>
    ),

    database: (
      <>
        <ellipse cx="12" cy="5" rx="8" ry="3" />
        <path d="M4 5v14c0 2 16 2 16 0V5M4 12c0 2 16 2 16 0" />
      </>
    ),

    info: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M12 11v6m0-10h.01" />
      </>
    ),

    quote: (
      <path d="M10 5H6L3 12v7h8v-7H6l4-7Zm11 0h-4l-3 7v7h8v-7h-5l4-7Z" />
    ),

    target: (
      <>
        <circle cx="12" cy="12" r="9" />
        <circle cx="12" cy="12" r="5" />
        <circle cx="12" cy="12" r="1" />
      </>
    ),

    filter: (
      <path d="M4 7h16M7 12h10m-7 5h4" />
    ),
  };

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {paths[name]}
    </svg>
  );
}


function formatLabel(value = "") {

  return String(value || "")
    .replace(/[_-]+/g, " ")
    .replace(
      /\b\w/g,
      (letter) => letter.toUpperCase()
    );
}


function formatNumber(value) {

  return new Intl.NumberFormat("en-IN").format(
    Number(value) || 0
  );
}


function percentage(value, total) {

  return total
    ? (
        (Number(value || 0) / total) * 100
      ).toFixed(1)
    : "0.0";
}


function getReviewText(review = {}) {

  return (
    review.review_text ||
    review.text ||
    review.review_title ||
    "No review text available."
  );
}


function getVoiceText(item, reviewMap) {

  return (
    item.review_text ||
    item.text ||
    item.quote ||
    item.review_title ||
    getReviewText(
      reviewMap[item.review_id] || {}
    )
  );
}


function SectionHeading({
  eyebrow,
  title,
  description,
  action,
}) {

  return (
    <div className="section-heading">

      <div>

        {eyebrow && (
          <p className="eyebrow">
            {eyebrow}
          </p>
        )}

        <h2>{title}</h2>

        {description && (
          <p className="section-description">
            {description}
          </p>
        )}

      </div>

      {action && <div>{action}</div>}

    </div>
  );
}


function MetricCard({
  icon,
  label,
  value,
  detail,
  accent = "green",
}) {

  return (
    <article className="metric-card">

      <div className={`metric-icon ${accent}`}>
        <Icon name={icon} />
      </div>

      <p>{label}</p>

      <h3>{value}</h3>

      <span>{detail}</span>

    </article>
  );
}


function SentimentBadge({ sentiment }) {

  return (
    <span
      className={
        `sentiment-badge ${sentiment || "neutral"}`
      }
    >
      <span />

      {formatLabel(sentiment || "unknown")}

    </span>
  );
}


function SentimentChart({ overview }) {

  const total = Number(
    overview.analyzed_reviews || 0
  );

  let offset = 0;

  const circles = SENTIMENTS.map((item) => {

    const count = Number(
      overview.sentiments?.[item.key] || 0
    );

    const length = total
      ? (count / total) * 100
      : 0;

    const circle = (
      <circle
        key={item.key}
        cx="90"
        cy="90"
        r="70"
        fill="none"
        stroke={item.color}
        strokeWidth="22"
        pathLength="100"
        strokeDasharray={`${length} ${100 - length}`}
        strokeDashoffset={-offset}
        transform="rotate(-90 90 90)"
      />
    );

    offset += length;

    return circle;
  });

  return (
    <div className="sentiment-chart">

      <div className="donut-wrapper">

        <svg
          viewBox="0 0 180 180"
          className="donut-chart"
        >

          <circle
            cx="90"
            cy="90"
            r="70"
            fill="none"
            stroke="#eceee8"
            strokeWidth="22"
          />

          {circles}

          <text
            x="90"
            y="87"
            textAnchor="middle"
            className="donut-number"
          >
            {formatNumber(total)}
          </text>

          <text
            x="90"
            y="105"
            textAnchor="middle"
            className="donut-label"
          >
            Reviews
          </text>

        </svg>

      </div>

      <div className="sentiment-legend">

        {SENTIMENTS.map((item) => {

          const count =
            overview.sentiments?.[item.key] || 0;

          return (
            <div
              className="legend-row"
              key={item.key}
            >

              <span
                className="legend-dot"
                style={{
                  background: item.color,
                }}
              />

              <span>{item.label}</span>

              <strong>
                {formatNumber(count)}
              </strong>

              <span className="legend-percent">
                {percentage(count, total)}%
              </span>

            </div>
          );
        })}

      </div>

    </div>
  );
}


function PlatformChart({ platforms }) {

  const maxReviews = Math.max(
    ...platforms.map(
      (platform) =>
        platform.analyzed_reviews || 0
    ),
    1
  );

  return (
    <div className="platform-chart">

      {platforms.map((platform) => (

        <div
          className="platform-chart-row"
          key={platform.source}
        >

          <div className="platform-chart-label">
            {formatLabel(platform.source)}
          </div>

          <div className="platform-bar-track">

            {SENTIMENTS.map((sentiment) => {

              const count =
                platform.sentiments?.[
                  sentiment.key
                ] || 0;

              return (
                <div
                  key={sentiment.key}
                  title={`${sentiment.label}: ${count}`}
                  style={{
                    background: sentiment.color,

                    width: `${
                      (count / maxReviews) * 100
                    }%`,
                  }}
                />
              );
            })}

          </div>

          <strong>
            {platform.analyzed_reviews || 0}
          </strong>

        </div>
      ))}

      <div className="chart-legend">

        {SENTIMENTS.map((item) => (

          <span key={item.key}>

            <i
              style={{
                background: item.color,
              }}
            />

            {item.label}

          </span>
        ))}

      </div>

    </div>
  );
}


function FeatureChart({ features }) {

  const maxMentions = Math.max(
    ...features.map(
      (feature) => feature.mentions || 0
    ),
    1
  );

  return (
    <div className="feature-chart">

      {features.map((feature) => (

        <div
          className="feature-row"
          key={feature.name}
        >

          <div className="feature-label">

            <strong>
              {formatLabel(feature.name)}
            </strong>

            <span>
              {feature.mentions} mentions
            </span>

          </div>

          <div className="feature-track">

            {SENTIMENTS.map((item) => {

              const count =
                feature[item.key] || 0;

              return (
                <div
                  key={item.key}
                  title={`${item.label}: ${count}`}
                  style={{
                    background: item.color,

                    width: `${
                      (count / maxMentions) * 100
                    }%`,
                  }}
                />
              );
            })}

          </div>

        </div>
      ))}

      <div className="chart-legend">

        {SENTIMENTS.map((item) => (

          <span key={item.key}>

            <i
              style={{
                background: item.color,
              }}
            />

            {item.label}

          </span>
        ))}

      </div>

    </div>
  );
}


function InsightList({ items, type }) {

  const isPro = type === "pro";

  const countKey = isPro
    ? "positive"
    : "negative";

  const maxCount = Math.max(
    ...items.map(
      (item) =>
        Number(item[countKey]) || 0
    ),
    1
  );

  if (!items.length) {

    return (
      <p className="empty-text">
        {isPro
          ? "No recurring positive aspects identified yet."
          : "No recurring complaints identified in this sample."}
      </p>
    );
  }

  return (
    <div className="insight-list">

      {items.map((item) => {

        const count =
          Number(item[countKey]) || 0;

        const label =
          item.bullet ||
          item.display_label ||
          formatLabel(item.name);

        return (
          <div
            className="insight-item"
            key={item.name}
          >

            <div className="insight-item-header">

              <span>
                {label}
              </span>

              <strong>
                {count} {count === 1 ? "review" : "reviews"}
              </strong>

            </div>

            <div className="insight-track">

              <div
                className={
                  isPro
                    ? "pro-fill"
                    : "con-fill"
                }
                style={{
                  width: `${
                    (count / maxCount) * 100
                  }%`,
                }}
              />

            </div>

          </div>
        );
      })}

    </div>
  );
}


function ReviewImageThumbnails({ images = [], reviewId, onPreview }) {
  const [broken, setBroken] = useState({});

  const validImages = (Array.isArray(images) ? images : [])
    .filter((url) => typeof url === "string" && url.trim() && !broken[url])
    .slice(0, 4);

  if (!validImages.length) {
    return null;
  }

  return (
    <div className="voice-photos" aria-label="Customer-uploaded photos">
      {validImages.map((url, idx) => (
        <button
          type="button"
          key={`${reviewId}-img-${idx}`}
          className="voice-photo-thumb"
          onClick={() => onPreview(url, `Customer photo ${idx + 1} (${reviewId})`)}
          title="View customer photo"
        >
          <img
            src={url}
            alt={`Customer review photo ${idx + 1}`}
            loading="lazy"
            referrerPolicy="no-referrer"
            onError={() =>
              setBroken((prev) => ({ ...prev, [url]: true }))
            }
          />
        </button>
      ))}
    </div>
  );
}


function Sidebar({
  activeSection,
  onNavigate,
  isOpen,
  onClose,
}) {

  return (
    <>

      {isOpen && (

        <button
          className="sidebar-overlay"
          onClick={onClose}
          aria-label="Close navigation"
        />
      )}

      <aside
        className={
          `sidebar ${isOpen ? "open" : ""}`
        }
      >

        <div className="brand">

          <div className="brand-icon">
            <Icon
              name="activity"
              size={25}
            />
          </div>

          <div>

            <h1>
              The <span>Review Room</span>
            </h1>

            <p>Product intelligence</p>

          </div>

          <button
            className="mobile-close icon-button"
            onClick={onClose}
            aria-label="Close menu"
          >
            <Icon name="close" />
          </button>

        </div>

        <div className="workspace-label">
          WORKSPACE
        </div>

        <nav className="sidebar-nav">

          {NAV_ITEMS.map((item) => (

            <button
              key={item.id}
              className={
                activeSection === item.id
                  ? "nav-item active"
                  : "nav-item"
              }
              onClick={() => {

                onNavigate(item.id);

                onClose();
              }}
            >

              <Icon
                name={item.icon}
                size={19}
              />

              <span>{item.label}</span>

            </button>
          ))}

        </nav>

        <div className="sidebar-bottom">

          <div className="sidebar-note">

            <Icon
              name="sparkles"
              size={21}
            />

            <p>

              <strong>Beyond the stars.</strong>

              Understand what customers actually feel.

            </p>

          </div>

          <div className="sidebar-footer">

            <span className="online-dot" />

            AI-powered analytics

          </div>

        </div>

      </aside>

    </>
  );
}


function EmptyDashboard({ onExample }) {

  return (
    <div className="empty-dashboard">

      <div className="empty-visual">

        <div className="empty-orbit orbit-one" />

        <div className="empty-orbit orbit-two" />

        <div className="empty-chart-card">

          <div className="empty-chart-header">

            <span>Customer sentiment</span>

            <Icon
              name="chart"
              size={20}
            />

          </div>

          <div className="empty-chart-bars">

            <span />
            <span />
            <span />
            <span />
            <span />
            <span />

          </div>

        </div>

        <div className="floating-card floating-top">

          <Icon
            name="sparkles"
            size={19}
          />

          AI-powered insights

        </div>

        <div className="floating-card floating-bottom">

          <Icon
            name="trending"
            size={19}
          />

          Real customer intelligence

        </div>

      </div>

      <div className="empty-content">

        <span className="welcome-tag">

          <Icon
            name="sparkles"
            size={15}
          />

          YOUR INTELLIGENCE WORKSPACE

        </span>

        <h2>

          Every review tells

          <br />

          <em>a bigger story.</em>

        </h2>

        <p>

          Enter any supported brand and product above
          to discover what customers love, what they
          dislike and what really influences their
          buying decisions.

        </p>

        <button
          className="example-button"
          onClick={onExample}
        >

          Try Minimalist Vitamin C Serum

          <Icon
            name="arrow"
            size={17}
          />

        </button>

      </div>

    </div>
  );
}


function LoadingDashboard({ brand, product }) {

  const steps = [
    "Resolving product identity",
    "Retrieving customer reviews",
    "Analyzing customer sentiment",
    "Extracting feature-level insights",
    "Preparing the intelligence report",
  ];

  return (
    <div className="loading-dashboard">

      <div className="loading-orb">

        <div />

        <Icon
          name="sparkles"
          size={34}
        />

      </div>

      <h2>
        Turning reviews into intelligence.
      </h2>

      <p>
        Analyzing {brand} — {product}
      </p>

      <div className="loading-steps">

        {steps.map((item, index) => (

          <div
            key={item}
            className="loading-step"
          >

            <span>{index + 1}</span>

            {item}

          </div>
        ))}

      </div>

      <small>

        Checking saved analysis first.
        New products can take longer.

      </small>

    </div>
  );
}


function App() {

  const analysisInFlight = useRef(false);

  const [brand, setBrand] = useState("");

  const [productName, setProductName] = useState("");

  const [productUrl, setProductUrl] = useState("");

  const [searchError, setSearchError] = useState("");

  const [data, setData] = useState(null);

  const [socialData, setSocialData] = useState(null);

  const [loading, setLoading] = useState(false);

  const [error, setError] = useState("");

  const [
    activeSection,
    setActiveSection,
  ] = useState("overview");

  const [scrollProgress, setScrollProgress] = useState(0);

  const [
    sidebarOpen,
    setSidebarOpen,
  ] = useState(false);

  const [
    featureLimit,
    setFeatureLimit,
  ] = useState(8);

  const [
    reviewSearch,
    setReviewSearch,
  ] = useState("");

  const [
    sentimentFilter,
    setSentimentFilter,
  ] = useState("all");

  const [
    platformFilter,
    setPlatformFilter,
  ] = useState("all");

  const [
    featureFilter,
    setFeatureFilter,
  ] = useState("all");

  const [
    expandedReview,
    setExpandedReview,
  ] = useState(null);

  const [
    visibleReviews,
    setVisibleReviews,
  ] = useState(10);

  const [productImageFailed, setProductImageFailed] = useState(false);

  const [previewPhoto, setPreviewPhoto] = useState(null);


  const overview = data?.overview || {};

  const summary = data?.summary || {};

  const platforms = data?.platforms || [];

  const features = data?.features || [];

  const pros = data?.top_pros || [];

  const cons = data?.top_cons || [];

  const keywords = data?.keywords || [];

  const commonComplaints = data?.common_complaints || [];

  const reviews = data?.review_insights || [];

  const customerVoice = data?.customer_voice || [];

  const socialPosts = socialData?.posts || [];

  useEffect(() => {
    setProductImageFailed(false);
    setPreviewPhoto(null);
  }, [data?.product?.canonical_name, data?.product?.product_image_url, data?.product?.image_url]);

  useEffect(() => {
    if (!previewPhoto) {
      return undefined;
    }
    const handleKey = (event) => {
      if (event.key === "Escape") {
        setPreviewPhoto(null);
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [previewPhoto]);

  useEffect(() => {
    const updateProgress = () => {
      const scrollable =
        document.documentElement.scrollHeight -
        window.innerHeight;

      setScrollProgress(
        scrollable > 0
          ? Math.min(
              100,
              Math.max(
                0,
                (window.scrollY / scrollable) * 100
              )
            )
          : 0
      );
    };

    updateProgress();
    window.addEventListener("scroll", updateProgress, {
      passive: true,
    });

    return () =>
      window.removeEventListener("scroll", updateProgress);
  }, []);

  useEffect(() => {
    if (!data) {
      return undefined;
    }

    const sections = NAV_ITEMS
      .map((item) => document.getElementById(item.id))
      .filter(Boolean);

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            setActiveSection(entry.target.id);
            entry.target.classList.add("section-visible");
          }
        });
      },
      {
        rootMargin: "-18% 0px -68% 0px",
        threshold: 0,
      }
    );

    sections.forEach((section) =>
      observer.observe(section)
    );

    return () => observer.disconnect();
  }, [data]);


  const reviewMap = useMemo(

    () =>
      Object.fromEntries(
        reviews.map(
          (review) => [
            review.review_id,
            review,
          ]
        )
      ),

    [reviews]
  );


  const filteredReviews = useMemo(() => {

    const query =
      reviewSearch.trim().toLowerCase();

    return reviews.filter((review) => {

      const text = [

        getReviewText(review),

        review.review_title,

        review.summary,

        review.source,

      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();


      const matchesSearch =
        !query || text.includes(query);


      const matchesSentiment =
        sentimentFilter === "all" ||
        review.sentiment === sentimentFilter;


      const matchesPlatform =
        platformFilter === "all" ||
        review.source === platformFilter;


      const matchesFeature =
        featureFilter === "all" ||
        (review.features || []).some(
          (feature) =>
            feature.name === featureFilter
        );


      return (
        matchesSearch &&
        matchesSentiment &&
        matchesPlatform &&
        matchesFeature
      );
    });

  }, [
    reviews,
    reviewSearch,
    sentimentFilter,
    platformFilter,
    featureFilter,
  ]);


  function navigateTo(section) {

    setActiveSection(section);

    document
      .getElementById(section)
      ?.scrollIntoView({
        behavior: "smooth",
        block: "start",
      });
  }


  async function analyzeProduct(event, example) {

    event?.preventDefault();

    if (analysisInFlight.current) {
      return;
    }

    const requestedBrand = example
      ? "Minimalist"
      : brand.trim();

    const requestedProduct = example
      ? "10% Vitamin C Serum"
      : productName.trim();

    const requestedUrl = example
      ? ""
      : productUrl.trim();

    if (requestedUrl) {
      try {
        const parsedUrl = new URL(requestedUrl);

        if (!["http:", "https:"].includes(parsedUrl.protocol)) {
          throw new Error("invalid");
        }
      } catch {
        setSearchError(
          "Enter a valid product URL beginning with http:// or https://."
        );
        return;
      }
    } else if (!requestedBrand || !requestedProduct) {
      setSearchError(
        "Enter both Brand and Product Name, or provide a Product URL."
      );
      return;
    }

    setSearchError("");


    analysisInFlight.current = true;


    if (example) {

      setBrand(requestedBrand);

      setProductName(requestedProduct);

      setProductUrl("");
    }

    if (requestedUrl) {
      setProductUrl(requestedUrl);
    }


    setLoading(true);

    setError("");

    setData(null);

    setSocialData(null);

    setFeatureLimit(8);

    setReviewSearch("");

    setSentimentFilter("all");

    setPlatformFilter("all");

    setFeatureFilter("all");

    setVisibleReviews(10);

    setExpandedReview(null);

    setActiveSection("overview");


    try {

      let response;
      let result;
      let lastError;

      for (const baseUrl of API_URLS) {
        try {
          response = await fetch(
            `${baseUrl}/api/dashboard/analyze`,
            {
              method: "POST",

              headers: {
                "Content-Type": "application/json",
              },

              body: JSON.stringify({
                brand: requestedBrand,
                product_name: requestedProduct,
                product_url: requestedUrl,
              }),
            }
          );

          result = await response.json();

          if (response.ok) {
            break;
          }

          lastError = result;

          if (
            response.status !== 404 &&
            response.status !== 502
          ) {
            break;
          }
        } catch (error) {
          lastError = error;
        }
      }

      if (!response) {
        throw lastError;
      }

      if (!response.ok) {
        const message =
          typeof result?.detail === "string"
            ? result.detail
            : "Unable to analyze this product.";

        throw new Error(message);
      }


      if (!result.overview || !result.product) {

        throw new Error(
          "The server returned an incomplete dashboard response."
        );
      }


      setData(result);

      let socialResult = null;
      for (const baseUrl of API_URLS) {
        try {
          const socialResponse = await fetch(
            `${baseUrl}/api/dashboard/social`,
            {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
              },
              body: JSON.stringify({
                brand: requestedBrand,
                product_name: requestedProduct,
                product_url: requestedUrl,
              }),
            }
          );
          if (socialResponse.ok) {
            socialResult = await socialResponse.json();
            break;
          }
        } catch {
          // Social discovery is optional and must not invalidate marketplace analysis.
        }
      }
      setSocialData(socialResult);

      window.scrollTo({
        top: 0,
        behavior: "smooth",
      });

    } catch (err) {

      setError(
        err.message ||
        "Something went wrong. Please try again."
      );

    } finally {

      analysisInFlight.current = false;
      setLoading(false);
    }
  }


  function downloadReport() {

    if (!data) return;

    const file = new Blob(
      [JSON.stringify(data, null, 2)],
      {
        type: "application/json",
      }
    );

    const url = URL.createObjectURL(file);

    const link = document.createElement("a");

    const filename = (
      data.product.canonical_name || "product"
    )
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-");

    link.href = url;

    link.download =
      `the-review-room-${filename}-report.json`;

    link.click();

    URL.revokeObjectURL(url);
  }


  const totalAnalyzed =
    overview.analyzed_reviews || 0;

  const positiveCount =
    overview.sentiments?.positive || 0;

  const positivePercent = percentage(
    positiveCount,
    totalAnalyzed
  );

  const verifiedPercent = percentage(
    overview.verified_purchases || 0,
    overview.total_reviews || 0
  );


  return (
    <div className="app-layout">

      <Sidebar
        activeSection={activeSection}
        onNavigate={navigateTo}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />


      <main className="main-content">

        <header className="topbar">

          <div
            className="scroll-progress"
            aria-hidden="true"
          >
            <span
              style={{
                width: `${scrollProgress}%`,
              }}
            />
          </div>

          <div className="topbar-title">

            <button
              className="mobile-menu icon-button"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open menu"
            >
              <Icon name="menu" />
            </button>

            <div>

              <span className="breadcrumb">
                Decision workspace / Real-world evidence
              </span>

              <h2>
                Dashboard<span>.</span>
              </h2>

            </div>

          </div>


          <div className="topbar-right">

            <div className="system-status">

              <span />

              Analysis workspace

            </div>

            {data && (

              <button
                className="secondary-button export-button"
                onClick={downloadReport}
              >

                <Icon
                  name="download"
                  size={17}
                />

                Export report

              </button>
            )}

          </div>

        </header>


        <div className="dashboard-content">

          <section className={`search-section${socialData ? " has-social-pulse" : ""}`}>

            <div>

              <p className="eyebrow">
                DISCOVER WHAT CUSTOMERS THINK
              </p>

              <h2>
                Curious to buy or not<span>?</span>
              </h2>

              <p>
                Read the real evidence before you decide.
              </p>

            </div>


            <form
              className="product-form"
              onSubmit={analyzeProduct}
            >

              <div className="input-group">

                <label htmlFor="brand">
                  Brand
                </label>

                <input
                  id="brand"
                  value={brand}
                  onChange={(event) =>
                    setBrand(event.target.value)
                  }
                  placeholder="e.g. Minimalist"
                />

              </div>


              <div className="input-group product-input">

                <label htmlFor="product">
                  Product name
                </label>

                <input
                  id="product"
                  value={productName}
                  onChange={(event) =>
                    setProductName(event.target.value)
                  }
                  placeholder="e.g. 10% Vitamin C Serum"
                />

              </div>


              <div className="input-group url-input">

                <label htmlFor="product-url">
                  Product URL <span>(optional)</span>
                </label>

                <div className="url-input-wrap">

                  <Icon name="link" size={17} />

                  <input
                    id="product-url"
                    type="url"
                    value={productUrl}
                    onChange={(event) => {
                      setProductUrl(event.target.value);
                      setSearchError("");
                    }}
                    placeholder="https://www.amazon.in/dp/..."
                  />

                </div>

              </div>


              <button
                className="primary-button"
                type="submit"
                disabled={loading}
              >

                {loading
                  ? "Analyzing..."
                  : "Analyze product"}

                <Icon
                  name="arrow"
                  size={19}
                />

              </button>

            </form>

            {socialData && (
              <a
                className="social-pulse-card"
                href="#social"
                aria-label="Jump to social media evidence"
              >
                <div className="social-pulse-topline">
                  <span className="social-pulse-icon">
                    <Icon name="globe" size={18} />
                  </span>
                  <span>Social pulse</span>
                  <strong>{socialData.post_count || 0}</strong>
                </div>
                <h3>What the internet is saying</h3>
                <p>
                  {socialData.post_count
                    ? "Public posts and videos matched to this product."
                    : "No relevant public posts found yet."}
                </p>
                <div className="social-pulse-platforms">
                  {["Instagram", "YouTube", "X (Twitter)"].map((platform) => (
                    <span key={platform}>
                      {platform === "X (Twitter)" ? "X" : platform}
                      <b>{socialData.platform_counts?.[platform] || 0}</b>
                    </span>
                  ))}
                </div>
              </a>
            )}

            <p className="search-hint">
              You can search with a product URL only, or enter both
              Brand and Product Name.
            </p>

            {searchError && (
              <p className="inline-search-error" role="alert">
                {searchError}
              </p>
            )}


            {error && (

              <div
                className="error-message"
                role="alert"
              >

                <Icon name="alert" />

                <div>

                  <strong>
                    Analysis could not be completed.
                  </strong>

                  <p>{error}</p>

                </div>

              </div>
            )}

          </section>


          {loading && (

            <LoadingDashboard
              brand={brand || "Product URL"}
              product={productName || productUrl}
            />
          )}


          {!loading && !data && (

            <EmptyDashboard
              onExample={() =>
                analyzeProduct(null, true)
              }
            />
          )}


          {!loading && data && (

            <div className="report-content report-book">

              {/* PRODUCT OVERVIEW */}

              <section
                id="overview"
                className="report-section"
              >

                <div className="product-header">

                  {(data.product.product_image_url || data.product.image_url) && !productImageFailed ? (
                    <div className="product-image-wrap">
                      <img
                        className="product-image"
                        src={data.product.product_image_url || data.product.image_url}
                        alt={`${data.product.canonical_name} product`}
                        referrerPolicy="no-referrer"
                        onError={() => setProductImageFailed(true)}
                      />
                    </div>
                  ) : (
                    <div
                      className="product-image-wrap product-image-placeholder"
                      aria-label="Product image unavailable"
                    >
                      <Icon name="package" size={40} />
                    </div>
                  )}

                  <div>

                    <div className="product-kicker">

                      <span className="report-dot" />

                      PRODUCT INTELLIGENCE REPORT

                    </div>

                    <h1>
                      {data.product.canonical_name}
                    </h1>

                    <p className="hero-editorial">
                      Every opinion tells a story.
                    </p>

                    <p>

                      {formatLabel(data.product.brand)}
                      {" · "}
                      {platforms.length} platforms
                      {" · "}
                      {formatNumber(
                        overview.total_reviews
                      )} reviews

                    </p>

                  </div>


                  <div className="product-status">

                    <Icon
                      name="check"
                      size={16}
                    />

                    Analysis complete

                  </div>

                </div>


                <div className="metrics-grid">

                  <MetricCard
                    icon="message"
                    label="Total reviews"
                    value={formatNumber(
                      overview.total_reviews
                    )}
                    detail={
                      `${formatNumber(totalAnalyzed)} analyzed by AI`
                    }
                  />


                  <MetricCard
                    icon="star"
                    label="Average rating"
                    value={
                      overview.average_rating != null
                        ? Number(
                            overview.average_rating
                          ).toFixed(2)
                        : "N/A"
                    }
                    detail={
                      `Out of 5 · ${overview.rated_reviews || 0} rated`
                    }
                    accent="gold"
                  />


                  <MetricCard
                    icon="trending"
                    label="Positive sentiment"
                    value={`${positivePercent}%`}
                    detail={
                      `${positiveCount} positive reviews`
                    }
                  />


                  <MetricCard
                    icon="shield"
                    label="Verified purchases"
                    value={formatNumber(
                      overview.verified_purchases
                    )}
                    detail={
                      `${verifiedPercent}% of all reviews`
                    }
                    accent="blue"
                  />


                  <MetricCard
                    icon="globe"
                    label="Platforms"
                    value={platforms.length}
                    detail="Sources analyzed"
                    accent="blue"
                  />


                  <MetricCard
                    icon="layers"
                    label="Features identified"
                    value={features.length}
                    detail="Customer discussion topics"
                    accent="gold"
                  />

                </div>

              </section>


              {/* SENTIMENT */}

              <section
                id="sentiment"
                className="report-section"
              >

                <SectionHeading
                  eyebrow="01 / CUSTOMER PERCEPTION"
                  title="The sentiment story"
                  description={
                    "Understand how customers feel beyond numerical ratings."
                  }
                />


                <div className="two-column">

                  <article className="panel">

                    <div className="panel-heading">

                      <div>

                        <h3>Sentiment distribution</h3>

                        <p>
                          AI-classified customer reviews
                        </p>

                      </div>

                      <div className="panel-icon">
                        <Icon name="chart" />
                      </div>

                    </div>

                    <SentimentChart
                      overview={overview}
                    />

                  </article>


                  <article className="panel perception-panel">

                    <div className="panel-heading">

                      <div>

                        <h3>
                          What the numbers say
                        </h3>

                        <p>
                          Reading between the reviews
                        </p>

                      </div>

                      <div className="panel-icon">
                        <Icon name="activity" />
                      </div>

                    </div>


                    <div className="perception-highlight">

                      <span>
                        POSITIVE CUSTOMER PERCEPTION
                      </span>

                      <strong>
                        {positivePercent}%
                      </strong>

                      <p>

                        {positiveCount} of {totalAnalyzed}
                        {" "}analyzed reviews were
                        classified as positive.

                      </p>

                    </div>


                    <div className="perception-detail">

                      <span className="mixed-dot" />

                      <div>

                        <strong>

                          {overview.sentiments?.mixed || 0}
                          {" "}mixed reviews

                        </strong>

                        <p>

                          Customers expressed both
                          appreciation and concerns
                          in these reviews.

                        </p>

                      </div>

                    </div>


                    <div className="perception-detail">

                      <span className="negative-dot" />

                      <div>

                        <strong>

                          {overview.sentiments?.negative || 0}
                          {" "}negative reviews

                        </strong>

                        <p>

                          Explore recurring complaints
                          in the feature intelligence
                          section.

                        </p>

                      </div>

                    </div>

                  </article>

                </div>

              </section>


              {/* PLATFORMS */}

              <section
                id="platforms"
                className="report-section"
              >

                <SectionHeading
                  eyebrow="02 / MARKETPLACE INTELLIGENCE"
                  title="Across the marketplaces"
                  description={
                    "Compare customer perception across every collected platform."
                  }
                />


                <article className="panel">

                  <div className="panel-heading">

                    <div>

                      <h3>
                        Platform sentiment comparison
                      </h3>

                      <p>
                        Distribution of analyzed reviews
                      </p>

                    </div>

                    <div className="panel-icon">
                      <Icon name="globe" />
                    </div>

                  </div>


                  <PlatformChart
                    platforms={platforms}
                  />


                  <div className="table-scroll">

                    <table className="data-table">

                      <thead>

                        <tr>

                          <th>Platform</th>

                          <th>Reviews</th>

                          <th>Avg. rating</th>

                          <th>Positive</th>

                          <th>Negative</th>

                          <th>Mixed</th>

                        </tr>

                      </thead>


                      <tbody>

                        {platforms.map((platform) => (

                          <tr key={platform.source}>

                            <td>

                              <strong>

                                {formatLabel(
                                  platform.source
                                )}

                              </strong>

                            </td>


                            <td>

                              {platform.total_reviews}

                            </td>


                            <td>

                              {platform.average_rating != null
                                ? `★ ${Number(
                                    platform.average_rating
                                  ).toFixed(2)}`
                                : "N/A"}

                            </td>


                            <td className="positive-text">

                              {platform.sentiments?.positive || 0}

                            </td>


                            <td className="negative-text">

                              {platform.sentiments?.negative || 0}

                            </td>


                            <td className="mixed-text">

                              {platform.sentiments?.mixed || 0}

                            </td>

                          </tr>
                        ))}

                      </tbody>

                    </table>

                  </div>


                  <p className="panel-footnote">

                    N/A means numerical ratings were
                    not available. Sentiment can still
                    be analyzed from review text.

                  </p>

                </article>

              </section>


              {/* FEATURES */}

              <section
                id="features"
                className="report-section"
              >

                <SectionHeading
                  eyebrow="03 / WHAT CUSTOMERS DISCUSS"
                  title="Feature intelligence"
                  description={
                    "Go beyond overall sentiment and understand individual product attributes."
                  }
                />


                <article className="panel">

                  <div className="panel-heading">

                    <div>

                      <h3>
                        Feature-level sentiment
                      </h3>

                      <p>

                        Positive, negative, neutral and
                        mixed mentions

                      </p>

                    </div>

                    <div className="panel-icon">
                      <Icon name="layers" />
                    </div>

                  </div>


                  <FeatureChart
                    features={features.slice(
                      0,
                      featureLimit
                    )}
                  />


                  {features.length > 8 && (

                    <button
                      className="text-button"
                      onClick={() =>
                        setFeatureLimit(
                          featureLimit === 8
                            ? features.length
                            : 8
                        )
                      }
                    >

                      {featureLimit === 8
                        ? `View all ${features.length} features`
                        : "Show fewer features"}

                      <Icon
                        name="arrow"
                        size={16}
                      />

                    </button>
                  )}


                  <p className="panel-footnote">

                    Feature mentions are counted
                    separately from overall review
                    sentiment. One review may mention
                    multiple features.

                  </p>

                  {keywords.length > 0 && (
                    <div className="keyword-block">
                      <span className="insight-kicker">
                        TOP KEYWORDS
                      </span>
                      <div className="keyword-pills">
                        {keywords.slice(0, 12).map((kw) => (
                          <span
                            className="keyword-pill"
                            key={kw.keyword}
                            title={`Score: ${kw.score}`}
                          >
                            {kw.keyword}
                            <strong>{kw.mentions}</strong>
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {commonComplaints.length > 0 && (
                    <div className="complaints-block">
                      <span className="insight-kicker negative-text">
                        RECURRING COMPLAINTS (2+ REVIEWS)
                      </span>
                      <div className="complaints-list">
                        {commonComplaints.slice(0, 6).map((item) => (
                          <div className="complaint-row" key={item.theme}>
                            <div>
                              <strong>{item.theme}</strong>
                              {item.representative_text && (
                                <p>“{item.representative_text}”</p>
                              )}
                            </div>
                            <span>
                              {item.mentions} reviews ({item.percentage}%)
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                </article>

              </section>


              {/* PROS AND CONS */}

              <section
                id="pros-cons"
                className="report-section"
              >

                <SectionHeading
                  eyebrow="04 / THE GOOD AND THE BAD"
                  title="What stands out"
                  description={
                    "The most frequently appreciated and criticized product features."
                  }
                />


                <div className="two-column">

                  <article className="panel pros-panel">

                    <div className="panel-heading">

                      <div>

                        <span className="insight-kicker positive-text">
                          THE STRENGTHS
                        </span>

                        <h3>
                          What customers love
                        </h3>

                        <p>

                          Most common positive feature
                          mentions

                        </p>

                      </div>

                      <div className="panel-icon positive-icon">

                        <Icon name="trending" />

                      </div>

                    </div>


                    <InsightList
                      items={pros}
                      type="pro"
                    />

                  </article>


                  <article className="panel cons-panel">

                    <div className="panel-heading">

                      <div>

                        <span className="insight-kicker negative-text">
                          THE WEAKNESSES
                        </span>

                        <h3>
                          Where it falls short
                        </h3>

                        <p>

                          Most common negative feature
                          mentions

                        </p>

                      </div>

                      <div className="panel-icon negative-icon">

                        <Icon name="activity" />

                      </div>

                    </div>


                    <InsightList
                      items={cons}
                      type="con"
                    />

                  </article>

                </div>

              </section>


              {/* CUSTOMER VOICE */}

              <section
                id="voice"
                className="report-section"
              >

                <SectionHeading
                  eyebrow="REAL PEOPLE, REAL OPINIONS"
                  title="The customer voice"
                  description={
                    "Genuine matched reviews, with original wording and source attribution."
                  }
                />


                {customerVoice.length ? (

                  <div className="voice-grid">

                    {customerVoice.map(
                      (item, index) => {

                        const review =
                          reviewMap[item.review_id] || {};

                        const sentiment =
                          item.sentiment ||
                          review.sentiment;

                        return (

                          <article
                            className={`voice-card sentiment-${sentiment || "neutral"}`}
                            key={
                              `${item.review_id}-${index}`
                            }
                          >

                            <div className="voice-header">

                              <SentimentBadge
                                sentiment={sentiment}
                              />

                            </div>


                            <blockquote>

                              “{getVoiceText(
                                item,
                                reviewMap
                              )}”

                            </blockquote>

                            <ReviewImageThumbnails
                              images={item.review_images || review.review_images || []}
                              reviewId={item.review_id}
                              onPreview={(url, alt) =>
                                setPreviewPhoto({ url, alt })
                              }
                            />


                            <div className="voice-footer">

                              <span className="voice-avatar">

                                {String(
                                  item.source ||
                                  review.source ||
                                  "C"
                                )
                                  .charAt(0)
                                  .toUpperCase()}

                              </span>


                              <div>

                                <strong>
                                  Customer review
                                </strong>

                                <span>

                                  {formatLabel(
                                    item.source ||
                                    review.source
                                  )}

                                </span>

                              </div>


                              <small>
                                {item.review_id}
                              </small>

                            </div>

                          </article>
                        );
                      }
                    )}

                  </div>

                ) : (

                  <article className="panel">

                    <p className="empty-text">

                      No representative customer
                      reviews available.

                    </p>

                  </article>
                )}

              </section>


              {/* SOCIAL MEDIA */}

              <section
                id="social"
                className="report-section"
              >

                <SectionHeading
                  eyebrow="06 / WHAT PEOPLE ARE DISCUSSING"
                  title="What social media says"
                  description="Discover what people and creators are saying about this product across public social platforms."
                />

                {socialPosts.length ? (
                  <>
                    <div className="social-platform-summary">
                      {["Instagram", "YouTube", "X (Twitter)"].map((platform) => (
                        <article className="panel social-platform-card" key={platform}>
                          <strong>{platform}</strong>
                          <span>{socialData?.platform_counts?.[platform] || 0} discovered</span>
                        </article>
                      ))}
                    </div>

                    <div className="social-post-grid">
                      {socialPosts.map((post) => (
                        <a
                          className="panel social-post-card"
                          key={`${post.platform}-${post.external_post_id}`}
                          href={post.post_url}
                          target="_blank"
                          rel="noreferrer"
                        >
                          {post.thumbnail_url && (
                            <img
                              className="social-post-thumbnail"
                              src={post.thumbnail_url}
                              alt=""
                              loading="lazy"
                              referrerPolicy="no-referrer"
                            />
                          )}
                          <div className="social-post-meta">
                            <span>{post.platform}</span>
                            {post.sentiment && (
                              <SentimentBadge sentiment={post.sentiment} />
                            )}
                          </div>
                          <h3>{post.title || "Public social post"}</h3>
                          {post.content && <p>{post.content}</p>}
                          <small>
                            {post.creator_name || "Creator not available"} ·
                            {" "}Product match {Math.round((post.product_match_confidence || 0) * 100)}%
                          </small>
                          <span className="social-open-link">Open original source</span>
                        </a>
                      ))}
                    </div>
                  </>
                ) : (
                  <article className="panel">
                    <p className="empty-text">
                      No relevant public social content was found for this product.
                      {" "}Restricted or login-gated content is not shown.
                    </p>
                  </article>
                )}

              </section>


              {/* VERDICT */}

              <section
                id="verdict"
                className="report-section"
              >

                <SectionHeading
                  eyebrow="07 / THE BIGGER PICTURE"
                  title="The intelligence verdict"
                  description={
                    "A consolidated AI interpretation of customer feedback."
                  }
                />


                <article className="verdict-card">

                  <div className="verdict-top">

                    <div className="verdict-icon">

                      <Icon
                        name="sparkles"
                        size={28}
                      />

                    </div>

                    <span>

                      GENERATED FROM CUSTOMER FEEDBACK

                    </span>

                    <Icon
                      name="activity"
                      size={32}
                    />

                  </div>


                  <div className="verdict-main">

                    <div>

                      <p className="verdict-label">
                        EXECUTIVE SUMMARY
                      </p>

                      <h3>

                        {summary.verdict ||
                          "No final verdict available."}

                      </h3>

                      <p>

                        {summary.executive_summary ||
                          "No executive summary available."}

                      </p>

                    </div>

                  </div>


                  <div className="verdict-bottom">

                    <div>

                      <Icon
                        name="target"
                        size={21}
                      />

                      <div>

                        <strong>
                          Recommendations
                        </strong>

                        <ul>

                          {(
                            Array.isArray(
                              summary.recommendation
                            )
                              ? summary.recommendation
                              : summary.recommendation
                                ? [summary.recommendation]
                                : []
                          ).map((item, index) => (

                            <li key={index}>
                              {item}
                            </li>
                          ))}

                        </ul>

                      </div>

                    </div>


                    <div>

                      <Icon
                        name="shield"
                        size={21}
                      />

                      <div>

                        <strong>
                          Before buying
                        </strong>

                        <ul>

                          {(
                            summary.buying_considerations || []
                          ).map((item, index) => (

                            <li key={index}>
                              {item}
                            </li>
                          ))}

                        </ul>

                      </div>

                    </div>

                  </div>


                  <p className="verdict-disclaimer">

                    AI-generated interpretation of
                    customer reviews. It is not a
                    guarantee of product performance.

                  </p>

                </article>

              </section>


              {/* PRODUCT MATCHING */}

              <section className="report-section">

                <article className="panel matching-panel">

                  <div className="panel-heading">

                    <div>

                      <p className="eyebrow">

                        BEHIND THE INTELLIGENCE

                      </p>

                      <h3>

                        How we identified this product

                      </h3>

                      <p>

                        Intelligent matching across
                        different product naming
                        conventions.

                      </p>

                    </div>

                    <div className="panel-icon">

                      <Icon name="database" />

                    </div>

                  </div>


                  <div className="matching-grid">

                    <div>

                      <span>Requested product</span>

                      <strong>

                        {data.product.requested_name}

                      </strong>

                    </div>


                    <div>

                      <span>Canonical product</span>

                      <strong>

                        {data.product.canonical_name}

                      </strong>

                    </div>


                    <div>

                      <span>
                        Matched database entries
                      </span>

                      <strong>

                        {data.product.matched_product_ids?.length || 0}

                      </strong>

                    </div>


                    <div>

                      <span>Collection status</span>

                      <strong>

                        {data.collection_attempted
                          ? "Collection attempted"
                          : "Existing reviews used"}

                      </strong>

                    </div>

                  </div>


                  {data.product.matched_products?.length > 0 && (

                    <div className="matched-names">

                      {data.product.matched_products.map(
                        (name, index) => (

                          <span key={index}>

                            <Icon
                              name="check"
                              size={14}
                            />

                            {typeof name === "string"
                              ? name
                              : name.product_name ||
                                name.name ||
                                String(name.id || "")}

                          </span>
                        )
                      )}

                    </div>
                  )}


                  {data.product.matching_reason && (

                    <p className="matching-reason">

                      <Icon
                        name="info"
                        size={17}
                      />

                      {data.product.matching_reason}

                    </p>
                  )}

                </article>

              </section>


              {/* REVIEW EXPLORER */}

              <section
                id="reviews"
                className="report-section"
              >

                <SectionHeading
                  eyebrow="07 / EXPLORE THE EVIDENCE"
                  title="Every review has a story"
                  description={
                    "Search, filter and inspect individual customer feedback and AI insights."
                  }
                />


                <article className="panel">

                  <div className="review-toolbar">

                    <div className="review-search">

                      <Icon
                        name="search"
                        size={19}
                      />

                      <input
                        placeholder="Search reviews or keywords..."
                        value={reviewSearch}
                        onChange={(event) => {

                          setReviewSearch(
                            event.target.value
                          );

                          setVisibleReviews(10);
                        }}
                      />

                    </div>


                    <select
                      value={sentimentFilter}
                      onChange={(event) => {

                        setSentimentFilter(
                          event.target.value
                        );

                        setVisibleReviews(10);
                      }}
                    >

                      <option value="all">
                        All sentiments
                      </option>

                      {SENTIMENTS.map((item) => (

                        <option
                          key={item.key}
                          value={item.key}
                        >

                          {item.label}

                        </option>
                      ))}

                    </select>


                    <select
                      value={platformFilter}
                      onChange={(event) => {

                        setPlatformFilter(
                          event.target.value
                        );

                        setVisibleReviews(10);
                      }}
                    >

                      <option value="all">
                        All platforms
                      </option>

                      {platforms.map((platform) => (

                        <option
                          key={platform.source}
                          value={platform.source}
                        >

                          {formatLabel(
                            platform.source
                          )}

                        </option>
                      ))}

                    </select>


                    <select
                      value={featureFilter}
                      onChange={(event) => {

                        setFeatureFilter(
                          event.target.value
                        );

                        setVisibleReviews(10);
                      }}
                    >

                      <option value="all">
                        All features
                      </option>

                      {features.map((feature) => (

                        <option
                          key={feature.name}
                          value={feature.name}
                        >

                          {formatLabel(
                            feature.name
                          )}

                        </option>
                      ))}

                    </select>

                  </div>


                  <div className="review-count">

                    Showing{" "}

                    {Math.min(
                      visibleReviews,
                      filteredReviews.length
                    )}

                    {" "}of{" "}

                    {filteredReviews.length}

                    {" "}matching reviews

                  </div>


                  <div className="review-list">

                    {filteredReviews
                      .slice(0, visibleReviews)
                      .map((review) => (

                        <div
                          className={`review-item sentiment-${review.sentiment || "neutral"}`}
                          key={review.review_id}
                        >

                          <button
                            className="review-main"
                            onClick={() =>

                              setExpandedReview(
                                expandedReview ===
                                review.review_id
                                  ? null
                                  : review.review_id
                              )
                            }
                          >

                            <div className="review-main-top">

                              <div>

                                <strong>

                                  {review.review_id}

                                </strong>

                                <span>

                                  {formatLabel(
                                    review.source
                                  )}

                                </span>

                              </div>


                              <SentimentBadge
                                sentiment={
                                  review.sentiment
                                }
                              />

                            </div>


                            {review.review_title && (

                              <h4>

                                {review.review_title}

                              </h4>
                            )}


                            <p>

                              {getReviewText(review)}

                            </p>


                            <div className="review-main-bottom">

                              <span>

                                {review.rating != null
                                  ? `★ ${review.rating}/5`
                                  : "Rating unavailable"}

                              </span>


                              {review.verified_purchase === true && (

                                <span className="verified-label">

                                  <Icon
                                    name="shield"
                                    size={15}
                                  />

                                  Verified purchase

                                </span>
                              )}


                              <span className="expand-label">

                                {expandedReview ===
                                review.review_id
                                  ? "Hide AI insight"
                                  : "View AI insight"}

                                <Icon
                                  name="arrow"
                                  size={15}
                                />

                              </span>

                            </div>

                          </button>


                          {expandedReview ===
                            review.review_id && (

                            <div className="review-details">

                              <div>

                                <Icon
                                  name="sparkles"
                                  size={18}
                                />

                                <strong>
                                  AI interpretation
                                </strong>

                              </div>


                              <p>

                                {review.summary ||
                                  "No additional summary available."}

                              </p>


                              {(review.features || []).length > 0 && (

                                <div className="review-feature-tags">

                                  {review.features.map(
                                    (feature, index) => (

                                      <div
                                        key={
                                          `${feature.name}-${index}`
                                        }
                                      >

                                        <SentimentBadge
                                          sentiment={
                                            feature.sentiment
                                          }
                                        />

                                        <strong>

                                          {formatLabel(
                                            feature.name
                                          )}

                                        </strong>

                                        {feature.reason && (

                                          <p>

                                            {feature.reason}

                                          </p>
                                        )}

                                      </div>
                                    )
                                  )}

                                </div>
                              )}

                            </div>
                          )}

                        </div>
                      ))}


                    {!filteredReviews.length && (

                      <p className="empty-text review-empty">

                        No reviews match the selected
                        filters.

                      </p>
                    )}

                  </div>


                  {visibleReviews <
                    filteredReviews.length && (

                    <button
                      className="secondary-button load-more"
                      onClick={() =>

                        setVisibleReviews(
                          (current) => current + 10
                        )
                      }
                    >

                      Load more reviews

                      <Icon
                        name="arrow"
                        size={17}
                      />

                    </button>
                  )}

                </article>

              </section>


              <footer className="dashboard-footer">

                <div>

                  <strong>The Review Room</strong>

                  <span>

                    Built to understand the voice
                    behind every review.

                  </span>

                </div>

                <span>

                  AI-powered product intelligence

                </span>

              </footer>

            </div>
          )}

        </div>

      </main>

      {previewPhoto && (
        <div
          className="photo-lightbox"
          role="dialog"
          aria-modal="true"
          aria-label={previewPhoto.alt}
          onClick={() => setPreviewPhoto(null)}
        >
          <div
            className="photo-lightbox-inner"
            onClick={(event) => event.stopPropagation()}
          >
            <button
              type="button"
              className="photo-lightbox-close"
              onClick={() => setPreviewPhoto(null)}
              aria-label="Close photo preview"
            >
              <Icon name="close" size={20} />
            </button>
            <img
              src={previewPhoto.url}
              alt={previewPhoto.alt}
              referrerPolicy="no-referrer"
            />
            <p>{previewPhoto.alt}</p>
          </div>
        </div>
      )}

    </div>
  );
}


export default App;

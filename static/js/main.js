// VERITAS AI FRONTEND CONTROLLER

// Global variables to store charts
let confidenceGauge = null;
let metricsChart = null;
let speedChart = null;
let currentPredictionResult = null; // Stash result for details navigation

// DOM Elements
document.addEventListener("DOMContentLoaded", () => {
    initApp();
    setupEventListeners();
    fetchHistory();
    fetchModelMetrics();
});

// App Initialization
function initApp() {
    // Set initial page view
    switchTab("landing");
    
    // Initialize gauge chart with 0 values
    initConfidenceGauge(0, "var(--primary)");
}

// Event Listeners Configuration
function setupEventListeners() {
    // Navigation Sidebar Buttons
    document.querySelectorAll(".nav-btn").forEach(btn => {
        btn.addEventListener("click", () => {
            const tabId = btn.getAttribute("data-tab");
            switchTab(tabId);
        });
    });

    // Dark/Light Theme Toggle
    const themeToggle = document.getElementById("theme-toggle");
    themeToggle.addEventListener("change", (e) => {
        if (e.target.checked) {
            document.documentElement.setAttribute("data-theme", "dark");
            document.querySelector(".theme-label").innerHTML = '<i class="fa-solid fa-moon"></i> Dark Mode';
        } else {
            document.documentElement.setAttribute("data-theme", "light");
            document.querySelector(".theme-label").innerHTML = '<i class="fa-solid fa-sun"></i> Light Mode';
        }
        // Redraw charts to update colors if necessary
        if (metricsChart) metricsChart.update();
        if (speedChart) speedChart.update();
    });

    // CTA Redirect Button
    document.getElementById("go-to-detector-btn").addEventListener("click", () => {
        switchTab("detector");
    });

    // Drag and Drop File Upload Listeners
    const dropzone = document.getElementById("file-dropzone");
    const fileInput = document.getElementById("file-input");
    const quickUploadBtn = document.getElementById("quick-upload-btn");

    quickUploadBtn.addEventListener("click", () => {
        switchTab("detector");
        fileInput.click();
    });

    dropzone.addEventListener("click", () => {
        fileInput.click();
    });

    fileInput.addEventListener("change", (e) => {
        handleFileSelect(e.target.files[0]);
    });

    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
    });

    dropzone.addEventListener("dragleave", () => {
        dropzone.classList.remove("dragover");
    });

    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        handleFileSelect(e.dataTransfer.files[0]);
    });

    // Button Actions
    document.getElementById("clear-btn").addEventListener("click", clearForm);
    document.getElementById("analyze-btn").addEventListener("click", runPredictionEngine);
    document.getElementById("remove-file-btn").addEventListener("click", removeFile);
    document.getElementById("refresh-history-btn").addEventListener("click", () => fetchHistory());

    // Search History filter
    document.getElementById("history-search-input").addEventListener("input", (e) => {
        fetchHistory(e.target.value);
    });
}

// SPA Routing / Tab Manager
function switchTab(tabId) {
    // Toggle navigation button classes
    document.querySelectorAll(".nav-btn").forEach(btn => {
        if (btn.getAttribute("data-tab") === tabId) {
            btn.classList.add("active");
        } else {
            btn.classList.remove("active");
        }
    });

    // Toggle view panes
    document.querySelectorAll(".view-pane").forEach(pane => {
        if (pane.id === `view-${tabId}`) {
            pane.classList.add("active");
        } else {
            pane.classList.remove("active");
        }
    });

    // Update Header Text dynamically
    const headerTitle = document.getElementById("page-title");
    const headerSubtitle = document.getElementById("page-subtitle");

    switch(tabId) {
        case "landing":
            headerTitle.textContent = "Welcome to Veritas AI";
            headerSubtitle.textContent = "A Startup-Grade Explainable misinformation detection engine.";
            break;
        case "detector":
            headerTitle.textContent = "AI Classification Hub";
            headerSubtitle.textContent = "Input news texts or articles to run predictions and view truth ratings.";
            break;
        case "explainability":
            headerTitle.textContent = "Explainable AI (XAI) Dashboard";
            headerSubtitle.textContent = "Individual word attribution analysis using SHAP local explanations.";
            break;
        case "analytics":
            headerTitle.textContent = "NLP Metrics Analytics";
            headerSubtitle.textContent = "Readability indices, key entities, sentiments, and tags extraction.";
            break;
        case "models":
            headerTitle.textContent = "Model Comparisons & Performance";
            headerSubtitle.textContent = "Evaluate metrics and latency matrices for Logistic Regression, Random Forest and XGBoost.";
            break;
        case "history":
            headerTitle.textContent = "Prediction Records Log";
            headerSubtitle.textContent = "Review past model executions and load them back into the prediction hub.";
            break;
    }
}

// Drag & Drop File Handling
function handleFileSelect(file) {
    if (!file) return;

    if (file.type !== "text/plain" && !file.name.endsWith(".txt")) {
        alert("Invalid file format. Please upload a standard text file (.txt).");
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    // Visual loading status
    const dropzone = document.getElementById("file-dropzone");
    dropzone.innerHTML = `<i class="fa-solid fa-spinner fa-spin dropzone-icon"></i><p>Reading file contents...</p>`;

    fetch("/upload", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        if (data.error) {
            alert(data.error);
            resetDropzone();
            return;
        }

        // Populate fields
        document.getElementById("article-title").value = data.title;
        document.getElementById("article-text").value = data.text;

        // Show file details box
        document.getElementById("file-details").style.display = "flex";
        document.getElementById("file-name").innerHTML = `<i class="fa-solid fa-file-lines"></i> ${file.name}`;
        dropzone.style.display = "none";
    })
    .catch(err => {
        console.error("Upload error:", err);
        alert("Failed to parse file.");
        resetDropzone();
    });
}

function removeFile() {
    document.getElementById("file-details").style.display = "none";
    document.getElementById("file-input").value = "";
    resetDropzone();
}

function resetDropzone() {
    const dropzone = document.getElementById("file-dropzone");
    dropzone.style.display = "block";
    dropzone.innerHTML = `
        <i class="fa-solid fa-cloud-arrow-up dropzone-icon"></i>
        <p>Drag and drop a article text file here or <span class="highlight">browse files</span></p>
        <span class="file-limit-lbl">Supports only standard text (.txt) files</span>
    `;
}

function clearForm() {
    document.getElementById("article-title").value = "";
    document.getElementById("article-text").value = "";
    removeFile();
    
    // Hide prediction result dashboard
    document.getElementById("prediction-card-result").style.display = "none";
    document.getElementById("prediction-card-placeholder").style.display = "flex";
}

// Initialize Confidence Gauge Chart (Semi-doughnut)
function initConfidenceGauge(value, color) {
    const ctx = document.getElementById("confidence-gauge").getContext("2d");
    
    if (confidenceGauge) {
        confidenceGauge.destroy();
    }

    confidenceGauge = new Chart(ctx, {
        type: 'doughnut',
        data: {
            datasets: [{
                data: [value, 100 - value],
                backgroundColor: [color, 'rgba(255, 255, 255, 0.05)'],
                borderWidth: 0,
                weight: 0.5
            }]
        },
        options: {
            rotation: -90,
            circumference: 180,
            cutout: '80%',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: { enabled: false }
            }
        }
    });
}

// REST API Prediction execution
function runPredictionEngine() {
    const title = document.getElementById("article-title").value.trim();
    const text = document.getElementById("article-text").value.trim();

    if (!text || text.split(/\s+/).length < 15) {
        alert("Please enter a valid news article text (minimum 15 words) before analyzing.");
        return;
    }

    // Toggle button state to loading
    const analyzeBtn = document.getElementById("analyze-btn");
    const originalText = analyzeBtn.innerHTML;
    analyzeBtn.disabled = true;
    analyzeBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Processing NLP Models...`;

    fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: title, text: text })
    })
    .then(res => res.json())
    .then(data => {
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = originalText;

        if (data.error) {
            alert(data.error);
            return;
        }

        // Save stashed results for explainability
        currentPredictionResult = data;
        currentPredictionResult.rawText = text;

        // Render response data
        displayPredictionResults(data);
        
        // Refresh records in history
        fetchHistory();
    })
    .catch(err => {
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = originalText;
        console.error("Prediction API error:", err);
        alert("Failed to analyze prediction from server.");
    });
}

// Display outputs in DOM
function displayPredictionResults(data) {
    // Hide placeholder, show results panel
    document.getElementById("prediction-card-placeholder").style.display = "none";
    const resultCard = document.getElementById("prediction-card-result");
    resultCard.style.display = "flex";

    // Set prediction badge
    const label = document.getElementById("result-label");
    label.textContent = data.prediction.toUpperCase();
    
    let gaugeColor = "var(--primary)";
    if (data.prediction === "Real News") {
        label.className = "badge-label bg-success";
        gaugeColor = "var(--success)";
    } else {
        label.className = "badge-label bg-danger";
        gaugeColor = "var(--danger)";
    }

    // Update gauge chart
    document.getElementById("confidence-pct").textContent = `${data.confidence}%`;
    initConfidenceGauge(data.confidence, gaugeColor);

    // Update Trust Score Speedometer
    document.getElementById("trust-rating-val").textContent = `${data.trust_score}/100`;
    const trustFill = document.getElementById("trust-fill-bar");
    trustFill.style.width = `${data.trust_score}%`;
    
    // Choose Trust bar color based on score
    if (data.trust_score >= 70) {
        trustFill.style.backgroundColor = "var(--success)";
    } else if (data.trust_score >= 40) {
        trustFill.style.backgroundColor = "var(--warning)";
    } else {
        trustFill.style.backgroundColor = "var(--danger)";
    }

    // Populate reasons list
    const reasonsList = document.getElementById("reasons-list");
    reasonsList.innerHTML = "";
    data.reasons.forEach(reason => {
        const li = document.createElement("li");
        li.textContent = reason;
        reasonsList.appendChild(li);
    });

    // --- POPULATE EXPLAINABILITY LISTS ---
    const realWordsList = document.getElementById("real-words-list");
    const fakeWordsList = document.getElementById("fake-words-list");
    realWordsList.innerHTML = "";
    fakeWordsList.innerHTML = "";

    // Render Real Contributors (Positive SHAP-like values)
    if (data.explanation.real_contributors.length === 0) {
        realWordsList.innerHTML = `<p class="text-muted text-center py-4">No significant positive word attributes detected.</p>`;
    } else {
        // Find max weight for bar width calculation
        const maxReal = Math.max(...data.explanation.real_contributors.map(w => Math.abs(w.weight)));
        data.explanation.real_contributors.forEach(item => {
            const widthPct = maxReal > 0 ? (item.weight / maxReal) * 100 : 0;
            const row = document.createElement("div");
            row.className = "impact-row";
            row.innerHTML = `
                <span class="impact-word" title="${item.word}">${item.word}</span>
                <div class="impact-bar-wrapper">
                    <div class="impact-bar" style="width: ${widthPct}%; background-color: var(--success);"></div>
                </div>
                <span class="impact-val text-success">+${item.weight}</span>
            `;
            realWordsList.appendChild(row);
        });
    }

    // Render Fake Contributors (Negative SHAP-like values)
    if (data.explanation.fake_contributors.length === 0) {
        fakeWordsList.innerHTML = `<p class="text-muted text-center py-4">No significant negative word attributes detected.</p>`;
    } else {
        const maxFake = Math.max(...data.explanation.fake_contributors.map(w => Math.abs(w.weight)));
        data.explanation.fake_contributors.forEach(item => {
            const widthPct = maxFake > 0 ? (Math.abs(item.weight) / maxFake) * 100 : 0;
            const row = document.createElement("div");
            row.className = "impact-row";
            row.innerHTML = `
                <span class="impact-word" title="${item.word}">${item.word}</span>
                <div class="impact-bar-wrapper">
                    <div class="impact-bar" style="width: ${widthPct}%; background-color: var(--danger);"></div>
                </div>
                <span class="impact-val text-danger">${item.weight}</span>
            `;
            fakeWordsList.appendChild(row);
        });
    }

    // --- RENDER SUSPICIOUS LANGUAGE HIGHLIGHTS ---
    const articleHighlightBox = document.getElementById("highlighted-article-text");
    articleHighlightBox.innerHTML = "";
    
    let highlightedText = currentPredictionResult.rawText;
    
    // Sort highlights by length descending to prevent replacing inner parts of longer highlights first
    const sortedHighlights = [...data.highlights].sort((a, b) => b.text.length - a.text.length);
    
    // Re-create highlighted text using a helper function to avoid nested replacement errors
    const replacementMap = new Map();
    let idCounter = 0;
    
    sortedHighlights.forEach(h => {
        const escapedTerm = h.text.replace(/[-\/\\^$*+?.()|[\]{}]/g, '\\$&');
        const regex = new RegExp(`\\b${escapedTerm}\\b`, 'gi');
        
        highlightedText = highlightedText.replace(regex, (matched) => {
            const placeholderId = `___HIGHLIGHT_PLACEHOLDER_${idCounter}___`;
            const titleTooltip = h.type.charAt(0).toUpperCase() + h.type.slice(1) + " Indicator";
            const spanHtml = `<span class="highlight-trigger ${h.type}" title="${titleTooltip}">${matched}</span>`;
            replacementMap.set(placeholderId, spanHtml);
            idCounter++;
            return placeholderId;
        });
    });
    
    // Restore placeholders
    replacementMap.forEach((html, placeholder) => {
        highlightedText = highlightedText.replace(placeholder, html);
    });

    articleHighlightBox.innerHTML = highlightedText;

    // --- POPULATE NLP METRICS PANELS ---
    document.getElementById("nlp-word-count").textContent = data.nlp.word_count.toLocaleString();
    
    // Sentiment
    const sentimentVal = data.nlp.sentiment_score;
    document.getElementById("nlp-sentiment").textContent = sentimentVal.toFixed(2);
    const sentBg = document.getElementById("nlp-sentiment-bg");
    const sentIcon = document.getElementById("nlp-sentiment-icon");
    const sentLbl = document.getElementById("nlp-sentiment-lbl");
    
    if (sentimentVal > 0.05) {
        sentBg.className = "stat-icon-bg bg-success-alpha";
        sentIcon.className = "fa-solid fa-face-smile text-success";
        sentLbl.textContent = "Positive Sentiment";
    } else if (sentimentVal < -0.05) {
        sentBg.className = "stat-icon-bg bg-danger-alpha";
        sentIcon.className = "fa-solid fa-face-frown text-danger";
        sentLbl.textContent = "Negative Sentiment";
    } else {
        sentBg.className = "stat-icon-bg bg-accent-alpha";
        sentIcon.className = "fa-solid fa-face-meh text-accent";
        sentLbl.textContent = "Neutral Sentiment";
    }

    // Readability
    document.getElementById("nlp-readability").textContent = data.nlp.readability_score;
    document.getElementById("nlp-readability-lbl").textContent = `Readability: ${data.nlp.readability_label}`;

    // Keywords
    const keywordContainer = document.getElementById("keywords-tags");
    keywordContainer.innerHTML = "";
    if (data.nlp.keywords.length === 0) {
        keywordContainer.innerHTML = `<p class="text-muted">No keywords extracted.</p>`;
    } else {
        data.nlp.keywords.forEach(kw => {
            const tag = document.createElement("span");
            tag.className = "keyword-tag";
            tag.textContent = kw;
            keywordContainer.appendChild(tag);
        });
    }

    // Entities NER Table
    const entitiesBody = document.querySelector("#entities-table tbody");
    entitiesBody.innerHTML = "";
    if (data.nlp.entities.length === 0) {
        entitiesBody.innerHTML = `<tr><td colspan="2" class="text-center text-muted">No named entities detected.</td></tr>`;
    } else {
        data.nlp.entities.forEach(ent => {
            const row = document.createElement("tr");
            
            let labelClass = "table-badge ";
            if (ent.label === "ORG") labelClass += "bg-primary-alpha text-primary";
            else if (ent.label === "GPE") labelClass += "bg-success-alpha text-success";
            else if (ent.label === "PERSON") labelClass += "bg-accent-alpha text-accent";
            else labelClass += "bg-danger-alpha text-danger";
            
            row.innerHTML = `
                <td><strong>${ent.text}</strong></td>
                <td><span class="${labelClass}">${ent.label}</span></td>
            `;
            entitiesBody.appendChild(row);
        });
    }
}

// Fetch historical record log lists
function fetchHistory(search = "") {
    let url = "/history";
    if (search) {
        url += `?search=${encodeURIComponent(search)}`;
    }

    fetch(url)
    .then(res => res.json())
    .then(historyList => {
        const tbody = document.querySelector("#history-table tbody");
        tbody.innerHTML = "";

        if (historyList.length === 0) {
            tbody.innerHTML = `<tr><td colspan="6" class="text-center text-muted">No historical prediction runs loaded.</td></tr>`;
            return;
        }

        historyList.forEach(item => {
            const date = new Date(item.created_at + 'Z').toLocaleString(undefined, {
                month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'
            });
            const tr = document.createElement("tr");
            tr.className = "table-hover";
            
            const badgeClass = item.prediction === "Real News" ? "table-badge bg-success-alpha text-success" : "table-badge bg-danger-alpha text-danger";
            const trustClass = item.trust_score >= 70 ? "text-success" : (item.trust_score >= 40 ? "text-warning" : "text-danger");
            const displayTitle = item.title ? item.title : (item.text.slice(0, 50) + "...");
            
            tr.innerHTML = `
                <td>${date}</td>
                <td><strong>${displayTitle}</strong></td>
                <td><span class="${badgeClass}">${item.prediction}</span></td>
                <td>${(item.confidence * 100).toFixed(0)}%</td>
                <td class="${trustClass}"><strong>${item.trust_score}/100</strong></td>
                <td class="text-right">
                    <button class="btn btn-secondary btn-icon" onclick="loadHistoryItem(${item.id}); event.stopPropagation();" title="Load into Detector"><i class="fa-solid fa-cloud-arrow-down"></i></button>
                    <button class="btn btn-secondary btn-icon" onclick="deleteHistoryItem(${item.id}); event.stopPropagation();" title="Delete record"><i class="fa-solid fa-trash-can text-danger"></i></button>
                </td>
            `;
            
            // Clicking row loads it
            tr.addEventListener("click", () => {
                loadHistoryItem(item.id);
            });
            tbody.appendChild(tr);
        });
    })
    .catch(err => {
        console.error("History fetch error:", err);
    });
}

// Load dynamic item from history
function loadHistoryItem(id) {
    // Show loading state
    switchTab("detector");
    
    fetch(`/history`)
    .then(res => res.json())
    .then(historyList => {
        const item = historyList.find(x => x.id === id);
        if (!item) return;

        // Populate form
        document.getElementById("article-title").value = item.title || "";
        document.getElementById("article-text").value = item.text;
        removeFile();

        // Assemble result response layout
        const mockResult = {
            id: item.id,
            prediction: item.prediction,
            confidence: item.confidence * 100,
            trust_score: item.trust_score,
            reasons: item.prediction === "Real News" ? 
                ["AI classifier validates article as highly likely real", "Headline structure is professional", "Language is neutral"] : 
                ["Sensational or emotionally charged language", "Low density of citations", "AI classifier flagged content"],
            highlights: item.suspicious_clauses,
            nlp: {
                word_count: item.text.split(/\s+/).length,
                readability_score: item.readability,
                readability_grade: 8.5,
                readability_label: item.readability >= 60 ? "Standard" : "Difficult",
                sentiment_score: item.sentiment,
                keywords: item.keywords,
                entities: item.entities
            },
            explanation: {
                base_value: 0.0,
                prediction_value: 0.0,
                // Feed dummy contributors or let it dynamically compute
                real_contributors: item.prediction === "Real News" ? item.keywords.slice(0, 5).map(k => ({ word: k, weight: 0.2, tfidf: 0.3 })) : [],
                fake_contributors: item.prediction === "Fake News" ? item.keywords.slice(0, 5).map(k => ({ word: k, weight: -0.2, tfidf: 0.3 })) : []
            }
        };

        // If explanation is loaded, stash it
        currentPredictionResult = mockResult;
        currentPredictionResult.rawText = item.text;

        displayPredictionResults(mockResult);
    });
}

// Delete item from history
function deleteHistoryItem(id) {
    if (!confirm("Are you sure you want to delete this prediction record?")) {
        return;
    }

    fetch(`/history/${id}`, {
        method: "DELETE"
    })
    .then(res => res.json())
    .then(data => {
        if (data.success) {
            fetchHistory();
        }
    })
    .catch(err => {
        console.error("Delete history error:", err);
    });
}

// Fetch model comparison scores and initialize dynamic compare charts
function fetchModelMetrics() {
    fetch("/metrics")
    .then(res => res.json())
    .then(metrics => {
        // Populate Matrix Table
        const tbody = document.querySelector("#metrics-table tbody");
        tbody.innerHTML = "";

        const labels = Object.keys(metrics);
        const accuracies = [];
        const precisions = [];
        const recalls = [];
        const f1s = [];
        const times = [];

        labels.forEach(modelName => {
            const data = metrics[modelName];
            accuracies.push(data.accuracy * 100);
            precisions.push(data.precision * 100);
            recalls.push(data.recall * 100);
            f1s.push(data.f1 * 100);
            times.push(data.training_time);

            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td><strong>${modelName}</strong></td>
                <td>${(data.accuracy * 100).toFixed(2)}%</td>
                <td>${(data.precision * 100).toFixed(2)}%</td>
                <td>${(data.recall * 100).toFixed(2)}%</td>
                <td>${(data.f1 * 100).toFixed(2)}%</td>
                <td>${data.training_time}s</td>
            `;
            tbody.appendChild(tr);
        });

        // Initialize Metrics Comparison Chart (Accuracy vs F1-score)
        const ctxMetrics = document.getElementById("model-metrics-chart").getContext("2d");
        if (metricsChart) metricsChart.destroy();
        metricsChart = new Chart(ctxMetrics, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Accuracy (%)',
                        data: accuracies,
                        backgroundColor: 'rgba(79, 70, 229, 0.75)',
                        borderColor: '#4f46e5',
                        borderWidth: 1
                    },
                    {
                        label: 'F1-Score (%)',
                        data: f1s,
                        backgroundColor: 'rgba(139, 92, 246, 0.75)',
                        borderColor: '#8b5cf6',
                        borderWidth: 1
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 100,
                        grid: { color: 'rgba(255,255,255,0.05)' },
                        ticks: { color: 'var(--text-muted)' }
                    },
                    x: {
                        grid: { display: false },
                        ticks: { color: 'var(--text-muted)' }
                    }
                },
                plugins: {
                    legend: { labels: { color: 'var(--text-main)' } }
                }
            }
        });

        // Initialize Speed Latency Chart
        const ctxSpeed = document.getElementById("model-speed-chart").getContext("2d");
        if (speedChart) speedChart.destroy();
        speedChart = new Chart(ctxSpeed, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Training Time (Sec)',
                    data: times,
                    backgroundColor: 'rgba(16, 185, 129, 0.75)',
                    borderColor: '#10b981',
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        grid: { color: 'rgba(255,255,255,0.05)' },
                        ticks: { color: 'var(--text-muted)' }
                    },
                    x: {
                        grid: { display: false },
                        ticks: { color: 'var(--text-muted)' }
                    }
                },
                plugins: {
                    legend: { labels: { color: 'var(--text-main)' } }
                }
            }
        });
    })
    .catch(err => {
        console.error("Metrics fetch error:", err);
    });
}

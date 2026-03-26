// javascipt.js
    const uploadArea = document.getElementById('upload-area');
    const fileInput  = document.getElementById('fileInput');
    const solveBtn   = document.getElementById('solve-btn');
    const resultBox  = document.getElementById('result-box');
    const resultText = document.getElementById('result-text');
    const resultSub  = document.getElementById('result-sub');

    let selectedFile = null;

    uploadArea.addEventListener('click', () => fileInput.click());

    uploadArea.addEventListener('dragover',  e => { e.preventDefault(); uploadArea.classList.add('dragover'); });
    uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('dragover'));
    uploadArea.addEventListener('drop', e => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('image/')) loadFile(file);
    });

    fileInput.addEventListener('change', e => {
        if (e.target.files[0]) loadFile(e.target.files[0]);
    });

    function loadFile(file) {
        selectedFile = file;
        const reader = new FileReader();
        reader.onload = e => {
            document.getElementById('preview-img').src = e.target.result;
            document.getElementById('preview-section').style.display = 'block';
            document.getElementById('filename-tag').textContent = file.name;
        };
        reader.readAsDataURL(file);

        resultBox.style.display  = 'none';
        solveBtn.disabled        = false;
        solveBtn.textContent     = '🔍  Yapay Zeka ile Çöz';
    }

    // API'ye gönder ve sonucu göster
    async function solve() {
        if (!selectedFile) return;

        solveBtn.disabled   = true;
        solveBtn.innerHTML  = '<span class="spinner"></span>Model çalışıyor...';
        resultBox.style.display = 'none';

        const formData = new FormData();
        formData.append('file', selectedFile);

        try {
            const res  = await fetch('/api/v1/solve', { method: 'POST', body: formData });
            const data = await res.json();

            if (res.ok) {
                // Başarı
                resultBox.className      = 'success';
                resultBox.style.display  = 'block';
                resultText.style.color   = 'var(--success)';
                resultText.textContent   = data.captcha_text || '???';
                resultSub.textContent    = `"${data.filename}" dosyası başarıyla çözümlendi`;
            } else {
                showError(data.detail || 'Sunucu hatası oluştu.');
            }
        } catch (err) {
            showError('API\'ye bağlanılamadı');
        } finally {
            solveBtn.disabled   = false;
            solveBtn.innerHTML  = '🔍  Tekrar Dene';
        }
    }

    function showError(message) {
        resultBox.className     = 'error';
        resultBox.style.display = 'block';
        resultText.style.color  = 'var(--error)';
        resultText.textContent  = message;
        resultSub.textContent   = '';
    }

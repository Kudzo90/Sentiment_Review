document.addEventListener('DOMContentLoaded', function() {
    // Single text form
    const singleForm = document.getElementById('singleForm');
    singleForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const text = document.getElementById('text').value.trim();
        if (!text) {
            alert('Please enter some text to analyze');
            return;
        }
        
        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ text })
            });
            
            if (!response.ok) {
                throw new Error('API request failed');
            }
            
            const result = await response.json();
            displaySingleResult(result);
        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred while analyzing the text');
        }
    });
    
    // Batch analysis form
    const batchForm = document.getElementById('batchForm');
    batchForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const batchText = document.getElementById('batchText').value.trim();
        if (!batchText) {
            alert('Please enter some texts to analyze');
            return;
        }
        
        const texts = batchText.split('\n').filter(text => text.trim() !== '');
        if (texts.length === 0) {
            alert('Please enter at least one valid text');
            return;
        }
        
        try {
            const response = await fetch('/api/predict/batch', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ texts })
            });
            
            if (!response.ok) {
                throw new Error('API request failed');
            }
            
            const result = await response.json();
            displayBatchResults(result);
        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred while analyzing the texts');
        }
    });
    
    // File upload form
    const fileForm = document.getElementById('fileForm');
    fileForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const fileInput = document.getElementById('fileUpload');
        if (!fileInput.files || fileInput.files.length === 0) {
            alert('Please select a file to upload');
            return;
        }
        
        const file = fileInput.files[0];
        const formData = new FormData();
        formData.append('file', file);
        
        try {
            const response = await fetch('/api/predict/file', {
                method: 'POST',
                body: formData
            });
            
            if (!response.ok) {
                throw new Error('API request failed');
            }
            
            const result = await response.json();
            displayFileResults(result);
        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred while processing the file');
        }
    });
    
    // Display functions
    function displaySingleResult(result) {
        const resultDiv = document.getElementById('singleResult');
        const sentimentResult = document.getElementById('sentimentResult');
        const confidenceBar = document.getElementById('confidenceBar');
        const confidenceValue = document.getElementById('confidenceValue');
        
        // Set sentiment result
        const sentiment = result.sentiment;
        const confidencePercent = Math.round(result.confidence * 100);
        
        sentimentResult.innerHTML = `
            <h5>Sentiment: <span class="badge ${sentiment === 'positive' ? 'bg-success' : 'bg-danger'}">${sentiment}</span></h5>
            <p>Score: ${result.score.toFixed(4)}</p>
        `;
        
        // Set confidence bar
        confidenceBar.style.width = `${confidencePercent}%`;
        confidenceBar.className = `progress-bar ${sentiment === 'positive' ? 'bg-success' : 'bg-danger'}`;
        confidenceValue.textContent = `${confidencePercent}%`;
        
        // Show result
        resultDiv.classList.remove('d-none');
    }
    
    function displayBatchResults(result) {
        const resultDiv = document.getElementById('batchResult');
        const resultsTable = document.getElementById('batchResultsTable');
        
        // Clear previous results
        resultsTable.innerHTML = '';
        
        // Add results to table
        result.results.forEach((item, index) => {
            const row = document.createElement('tr');
            const sentiment = item.sentiment;
            const confidencePercent = Math.round(item.confidence * 100);
            
            row.innerHTML = `
                <td>${index + 1}</td>
                <td>${truncateText(item.text, 50)}</td>
                <td><span class="badge ${sentiment === 'positive' ? 'bg-success' : 'bg-danger'}">${sentiment}</span></td>
                <td>${confidencePercent}%</td>
            `;
            
            resultsTable.appendChild(row);
        });
        
        // Show result
        resultDiv.classList.remove('d-none');
    }
    
    function displayFileResults(result) {
        const resultDiv = document.getElementById('fileResult');
        const fileMessage = document.getElementById('fileMessage');
        const resultsTable = document.getElementById('fileResultsTable');
        
        // Set message
        fileMessage.textContent = result.message;
        
        // Clear previous results
        resultsTable.innerHTML = '';
        
        // Add sample results to table
        result.sample_results.forEach((item, index) => {
            const row = document.createElement('tr');
            const sentiment = item.sentiment;
            const confidencePercent = Math.round(item.confidence * 100);
            
            row.innerHTML = `
                <td>${index + 1}</td>
                <td>${truncateText(item.text, 50)}</td>
                <td><span class="badge ${sentiment === 'positive' ? 'bg-success' : 'bg-danger'}">${sentiment}</span></td>
                <td>${confidencePercent}%</td>
            `;
            
            resultsTable.appendChild(row);
        });
        
        // Show result
        resultDiv.classList.remove('d-none');
    }
    
    function truncateText(text, maxLength) {
        if (text.length <= maxLength) return text;
        return text.substring(0, maxLength) + '...';
    }
});
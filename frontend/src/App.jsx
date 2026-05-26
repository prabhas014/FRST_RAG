import { useState, useRef, useEffect } from 'react'
import './index.css'

function App() {
  const [messages, setMessages] = useState([
    { role: 'ai', content: 'Hello! I am your Advanced RAG Assistant. Ask me anything about the knowledge base or upload new documents!' }
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const messagesEndRef = useRef(null);
  
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSend = async (e) => {
    e.preventDefault();
    if (!input.trim()) return;

    const userMessage = { role: 'user', content: input };
    setMessages(prev => [...prev, userMessage]);
    setInput('');
    setLoading(true);

    const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';

    try {
      const res = await fetch(`${API_BASE}/api/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ query: userMessage.content })
      });
      
      const data = await res.json();
      setMessages(prev => [...prev, { role: 'ai', content: data.answer, sources: data.sources }]);
    } catch (err) {
      setMessages(prev => [...prev, { role: 'ai', content: 'Error connecting to the server.' }]);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);
    setUploading(true);

    const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';

    try {
      const res = await fetch(`${API_BASE}/api/upload`, {
        method: 'POST',
        body: formData
      });
      
      if (!res.ok) {
        let errorText = res.statusText;
        try {
          const errData = await res.json();
          errorText = JSON.stringify(errData);
        } catch(e) {}
        throw new Error(`Server returned ${res.status}: ${errorText}`);
      }
      
      const data = await res.json();
      setMessages(prev => [...prev, { role: 'ai', content: `System: ${data.message || JSON.stringify(data)}` }]);
    } catch (err) {
      setMessages(prev => [...prev, { role: 'ai', content: `System: Failed to upload file. Error: ${err.message}` }]);
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="app-container">
      <div className="glass-panel main-chat">
        
        <header className="chat-header">
          <div className="header-title">
            <div className="pulse-dot"></div>
            <h1>Icarus OS</h1>
          </div>
          <div className="upload-container">
            <label className="upload-btn" htmlFor="file-upload">
              {uploading ? 'Uploading...' : 'Upload File'}
            </label>
            <input 
              id="file-upload" 
              type="file" 
              accept=".pdf,.docx,.txt" 
              onChange={handleFileUpload} 
              disabled={uploading}
              style={{display: 'none'}} 
            />
          </div>
        </header>

        <div className="messages-container">
          {messages.map((msg, idx) => (
            <div key={idx} className={`message-wrapper ${msg.role}`}>
              <div className="message-bubble">
                {msg.content}
                {msg.sources && msg.sources.length > 0 && (
                  <div className="sources-container">
                    <strong>Sources:</strong>
                    <ul>
                      {msg.sources.map((src, i) => (
                        <li key={i}>{src.substring(0, 100)}...</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          ))}
          {loading && (
            <div className="message-wrapper ai">
              <div className="message-bubble loading">
                <div className="dot"></div>
                <div className="dot"></div>
                <div className="dot"></div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <form className="input-area" onSubmit={handleSend}>
          <input 
            type="text" 
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question..."
            disabled={loading}
          />
          <button type="submit" disabled={loading || !input.trim()}>
            Send
          </button>
        </form>
        
      </div>
    </div>
  )
}

export default App

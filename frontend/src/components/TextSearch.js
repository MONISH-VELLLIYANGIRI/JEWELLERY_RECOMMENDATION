import React, {useState} from 'react'
import axios from 'axios'

export default function TextSearch(){
  const [q, setQ] = useState('')
  const [results, setResults] = useState([])

  async function submit(){
    const res = await axios.post('/recommend/text', {text: q})
    setResults(res.data.recommendations || [])
  }

  return (
    <div>
      <input value={q} onChange={e=>setQ(e.target.value)} placeholder="Describe what you want" style={{width:400}} />
      <button onClick={submit}>Search</button>
      <div>
        {results.map((r,i)=> (
          <div key={i}>{r.item.name || r.item.image || 'item'} — score {r.score.toFixed(2)}</div>
        ))}
      </div>
    </div>
  )
}

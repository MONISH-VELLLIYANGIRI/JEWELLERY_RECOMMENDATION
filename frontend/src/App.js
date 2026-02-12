import React from 'react'
import TextSearch from './components/TextSearch'
import ImageUpload from './components/ImageUpload'
import RecommendationGrid from './components/RecommendationGrid'

export default function App(){
  return (
    <div style={{padding:20}}>
      <h2>Multimodal Jewelry Recommender</h2>
      <TextSearch />
      <ImageUpload />
      <RecommendationGrid />
    </div>
  )
}

'use client';

/**
 * Drop-in replacement for app/page.tsx that talks to the live CLIP backend
 * (research/tier3_live_demo/backend.py).
 *
 * Differences from the original:
 *  - Sends the actual uploaded file (FormData), not a hardcoded filename.
 *  - Lets the user toggle between few-shot (image prototypes) and zero-shot
 *    (text prompts) modes.
 *  - Renders top-3 predictions with confidences.
 */

import type React from 'react';
import { useCallback, useState } from 'react';
import {
  Upload,
  Satellite,
  CheckCircle,
  XCircle,
  RotateCcw,
  Globe,
  MapPin,
  Layers,
  Target,
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import { Alert, AlertDescription } from '@/components/ui/alert';

interface TopPrediction {
  class: string;
  confidence: number;
}

interface ClassifyResponse {
  filename: string;
  mode: 'fewshot' | 'zeroshot';
  predicted_class: string;
  confidence: number;
  top3: TopPrediction[];
}

const API_URL = 'http://127.0.0.1:8000/classify';

export default function SatelliteClassifier() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<ClassifyResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [mode, setMode] = useState<'fewshot' | 'zeroshot'>('fewshot');

  const handleDrag = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') setDragActive(true);
    else if (e.type === 'dragleave') setDragActive(false);
  }, []);

  const handleFileSelect = (file: File) => {
    setSelectedFile(file);
    setError(null);
    setPrediction(null);
    const reader = new FileReader();
    reader.onload = (e) => setImagePreview(e.target?.result as string);
    reader.readAsDataURL(file);
  };

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files?.[0]) handleFileSelect(e.dataTransfer.files[0]);
  }, []);

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.[0]) handleFileSelect(e.target.files[0]);
  };

  const classify = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append('file', selectedFile);
      fd.append('mode', mode);
      const res = await fetch(API_URL, { method: 'POST', body: fd });
      if (!res.ok) throw new Error(`Backend error: ${res.status}`);
      const json: ClassifyResponse = await res.json();
      setPrediction(json);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Classification failed');
    } finally {
      setLoading(false);
    }
  };

  const resetUpload = () => {
    setSelectedFile(null);
    setImagePreview(null);
    setPrediction(null);
    setError(null);
  };

  const confidencePercentage = prediction
    ? Math.round(prediction.confidence * 100)
    : 0;

  const formatClassName = (c: string) =>
    c.replace(/_/g, ' ').replace(/([A-Z])/g, ' $1').trim();

  return (
    <div className='min-h-screen bg-gradient-to-br from-slate-50 via-blue-50 to-green-50'>
      <div className='container mx-auto px-4 py-8'>
        <div className='text-center mb-8'>
          <div className='flex items-center justify-center gap-3 mb-4'>
            <Globe className='h-10 w-10 text-blue-600' />
            <h1 className='text-4xl font-bold bg-gradient-to-r from-blue-700 via-green-600 to-teal-600 bg-clip-text text-transparent'>
              SatelliteVision AI
            </h1>
          </div>
          <p className='text-gray-700 text-lg'>
            Few-Shot Remote Sensing Image Classification — Live CLIP backend
          </p>
        </div>

        <div className='max-w-6xl mx-auto space-y-6'>
          {/* Mode toggle */}
          <Card className='bg-white/70 backdrop-blur-sm'>
            <CardContent className='p-4 flex items-center gap-3 justify-center'>
              <span className='text-sm text-gray-600'>Mode:</span>
              <Button
                variant={mode === 'fewshot' ? 'default' : 'outline'}
                size='sm'
                onClick={() => setMode('fewshot')}
              >
                Few-shot (image prototypes)
              </Button>
              <Button
                variant={mode === 'zeroshot' ? 'default' : 'outline'}
                size='sm'
                onClick={() => setMode('zeroshot')}
              >
                Zero-shot (text prompts)
              </Button>
            </CardContent>
          </Card>

          {/* Upload section */}
          <Card className='border-2 border-dashed border-green-300 hover:border-blue-400 transition-colors bg-white/70 backdrop-blur-sm'>
            <CardContent className='p-8'>
              <div
                className={`relative ${dragActive ? 'bg-blue-50' : ''} rounded-lg transition-colors`}
                onDragEnter={handleDrag}
                onDragLeave={handleDrag}
                onDragOver={handleDrag}
                onDrop={handleDrop}
              >
                {!selectedFile ? (
                  <div className='text-center'>
                    <Satellite className='w-16 h-16 text-blue-500 mx-auto mb-4' />
                    <h3 className='text-lg font-semibold text-gray-700 mb-2'>
                      Upload Satellite Imagery
                    </h3>
                    <p className='text-gray-600 mb-4'>
                      Drag and drop, or click to browse
                    </p>
                    <input
                      type='file'
                      accept='image/*'
                      onChange={handleFileInputChange}
                      className='hidden'
                      id='file-upload'
                    />
                    <label htmlFor='file-upload'>
                      <Button asChild className='bg-gradient-to-r from-blue-600 to-green-600'>
                        <span>
                          <Satellite className='mr-2 h-4 w-4' />
                          Select Image
                        </span>
                      </Button>
                    </label>
                  </div>
                ) : (
                  <div className='space-y-4'>
                    <div className='flex items-center justify-between'>
                      <div className='flex items-center gap-3'>
                        <MapPin className='h-6 w-6 text-green-600' />
                        <span className='font-medium text-gray-700'>
                          {selectedFile.name}
                        </span>
                        <Badge variant='outline' className='text-xs'>
                          {(selectedFile.size / 1024 / 1024).toFixed(2)} MB
                        </Badge>
                      </div>
                      <Button variant='outline' size='sm' onClick={resetUpload}>
                        <RotateCcw className='mr-2 h-4 w-4' />
                        Reset
                      </Button>
                    </div>

                    {!prediction && (
                      <Button
                        onClick={classify}
                        disabled={loading}
                        className='w-full bg-gradient-to-r from-green-600 to-teal-600'
                      >
                        <Target className='mr-2 h-4 w-4' />
                        {loading ? 'Analyzing imagery…' : `Classify (${mode})`}
                      </Button>
                    )}
                  </div>
                )}
              </div>
            </CardContent>
          </Card>

          {/* Preview + results */}
          {imagePreview && (
            <div className='grid lg:grid-cols-3 gap-6'>
              <Card className='lg:col-span-1 bg-white/70 backdrop-blur-sm'>
                <CardHeader>
                  <CardTitle className='flex items-center gap-2'>
                    <Layers className='h-5 w-5 text-blue-600' />
                    Image
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <img
                    src={imagePreview}
                    alt='preview'
                    className='w-full h-64 object-cover rounded-lg border'
                  />
                </CardContent>
              </Card>

              <Card className='lg:col-span-2 bg-white/70 backdrop-blur-sm'>
                <CardHeader>
                  <CardTitle className='flex items-center gap-2'>
                    <Target className='h-5 w-5 text-green-600' />
                    Prediction
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  {error && (
                    <Alert className='border-red-200 bg-red-50'>
                      <XCircle className='h-4 w-4 text-red-600' />
                      <AlertDescription className='text-red-700'>
                        {error}
                      </AlertDescription>
                    </Alert>
                  )}

                  {prediction && (
                    <div className='space-y-6'>
                      <div className='p-4 rounded-lg border-2 border-dashed border-gray-200 bg-gray-50'>
                        <div className='flex items-center gap-3 mb-2'>
                          <CheckCircle className='h-8 w-8 text-green-600' />
                          <Badge>{prediction.mode}</Badge>
                        </div>
                        <p className='text-2xl font-bold'>
                          {formatClassName(prediction.predicted_class)}
                        </p>
                        <p className='text-sm text-gray-600'>
                          Predicted class
                        </p>
                      </div>

                      <div>
                        <div className='flex justify-between items-center mb-2'>
                          <p className='font-medium text-gray-700'>Confidence</p>
                          <span className='text-2xl font-bold'>
                            {confidencePercentage}%
                          </span>
                        </div>
                        <Progress value={confidencePercentage} className='h-3' />
                      </div>

                      <div>
                        <p className='font-medium text-gray-700 mb-2'>Top-3</p>
                        <div className='space-y-2'>
                          {prediction.top3.map((p) => (
                            <div
                              key={p.class}
                              className='flex justify-between items-center p-2 bg-gray-50 rounded'
                            >
                              <span className='font-medium'>
                                {formatClassName(p.class)}
                              </span>
                              <span className='text-sm text-gray-600'>
                                {(p.confidence * 100).toFixed(1)}%
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>

                      <Button
                        onClick={resetUpload}
                        variant='outline'
                        className='w-full'
                      >
                        <Upload className='mr-2 h-4 w-4' />
                        Analyze new image
                      </Button>
                    </div>
                  )}

                  {!loading && !error && !prediction && selectedFile && (
                    <div className='text-center text-gray-500 py-8'>
                      <Satellite className='h-12 w-12 text-gray-400 mx-auto mb-3' />
                      <p>Click classify to run CLIP inference.</p>
                    </div>
                  )}
                </CardContent>
              </Card>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

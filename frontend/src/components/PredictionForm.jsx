import { useEffect, useState } from 'react'
import './PredictionForm.css'

// Base URL of the FastAPI backend. Centralized here so it only needs to
// change in one place if the backend ever runs somewhere else.
const API_BASE_URL = 'http://127.0.0.1:8000'

// These must exactly match the categories the backend/model were trained on.
const PROPERTY_TYPES = [
  'Apartment',
  'Condominium',
  'Duplex',
  'Flat',
  'Others',
  'Service Residence',
  'Soho',
  'Studio',
  'Townhouse Condo',
]

const FURNISHED_OPTIONS = ['Fully Furnished', 'Partially Furnished', 'Not Furnished']

// The values a fresh, empty form should start with.
const INITIAL_FORM_DATA = {
  location: '',
  property_type: PROPERTY_TYPES[0],
  rooms: '',
  bathroom: '',
  parking: '',
  size_sqft: '',
  furnished: FURNISHED_OPTIONS[0],
  completion_year: '',
}

// Turns the various error shapes FastAPI can send back into one readable string.
// - 404 (bad location) -> { detail: "some string" }
// - 422 (validation)   -> { detail: [{ loc: [...], msg: "...", ... }, ...] }
function extractErrorMessage(status, body) {
  const detail = body?.detail

  if (typeof detail === 'string') {
    return detail
  }

  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        const field = item.loc?.[item.loc.length - 1]
        return field ? `${field}: ${item.msg}` : item.msg
      })
      .join(' | ')
  }

  return `Request failed with status ${status}.`
}

function PredictionForm() {
  // --- Locations dropdown state ---
  const [locations, setLocations] = useState([])
  const [locationsError, setLocationsError] = useState(null)
  const [locationsLoading, setLocationsLoading] = useState(true)

  // --- Form field state ---
  const [formData, setFormData] = useState(INITIAL_FORM_DATA)

  // --- Prediction request state ---
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [submitError, setSubmitError] = useState(null)

  // Fetch the list of known locations once, when the component first mounts.
  useEffect(() => {
    async function loadLocations() {
      try {
        const response = await fetch(`${API_BASE_URL}/locations`)
        if (!response.ok) {
          throw new Error(`Failed to load locations (status ${response.status}).`)
        }
        const data = await response.json()
        setLocations(data.locations)
      } catch (err) {
        setLocationsError(
          'Could not load locations. Make sure the backend is running at ' +
            API_BASE_URL,
        )
      } finally {
        setLocationsLoading(false)
      }
    }

    loadLocations()
  }, [])

  // Single change handler shared by every input/select, keyed by its `name`.
  function handleChange(event) {
    const { name, value } = event.target
    setFormData((previous) => ({ ...previous, [name]: value }))
  }

  async function handleSubmit(event) {
    event.preventDefault()

    setIsSubmitting(true)
    setSubmitError(null)
    setPrediction(null)

    // Build the JSON body expected by POST /predict, converting the number
    // inputs from strings (what HTML inputs always give you) to numbers.
    // completion_year is optional, so it's only included if the user typed one.
    const payload = {
      location: formData.location,
      property_type: formData.property_type,
      rooms: Number(formData.rooms),
      bathroom: Number(formData.bathroom),
      parking: Number(formData.parking),
      size_sqft: Number(formData.size_sqft),
      furnished: formData.furnished,
      ...(formData.completion_year !== ''
        ? { completion_year: Number(formData.completion_year) }
        : {}),
    }

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })

      const body = await response.json()

      if (!response.ok) {
        setSubmitError(extractErrorMessage(response.status, body))
        return
      }

      setPrediction(body)
    } catch (err) {
      // Network-level failure - e.g. the backend isn't running at all.
      setSubmitError(
        'Could not reach the server. Is the backend running at ' + API_BASE_URL + '?',
      )
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <div className="prediction-form-wrapper">
      <h1>Rental Price Prediction</h1>
      <p className="subtitle">
        Fill in the property details below to get an estimated monthly rent.
      </p>

      {locationsError && <p className="error-banner">{locationsError}</p>}

      <form className="prediction-form" onSubmit={handleSubmit}>
        <div className="form-grid">
          <label className="field">
            <span>Location</span>
            <select
              name="location"
              value={formData.location}
              onChange={handleChange}
              required
              disabled={locationsLoading}
            >
              <option value="" disabled>
                {locationsLoading ? 'Loading locations...' : 'Select a location'}
              </option>
              {locations.map((location) => (
                <option key={location} value={location}>
                  {location}
                </option>
              ))}
            </select>
          </label>

          <label className="field">
            <span>Property Type</span>
            <select
              name="property_type"
              value={formData.property_type}
              onChange={handleChange}
              required
            >
              {PROPERTY_TYPES.map((type) => (
                <option key={type} value={type}>
                  {type}
                </option>
              ))}
            </select>
          </label>

          <label className="field">
            <span>Size (sqft)</span>
            <input
              type="number"
              name="size_sqft"
              value={formData.size_sqft}
              onChange={handleChange}
              min="1"
              step="any"
              required
            />
          </label>

          <label className="field">
            <span>Bedrooms (rooms)</span>
            <input
              type="number"
              name="rooms"
              value={formData.rooms}
              onChange={handleChange}
              min="0"
              required
            />
          </label>

          <label className="field">
            <span>Bathrooms</span>
            <input
              type="number"
              name="bathroom"
              value={formData.bathroom}
              onChange={handleChange}
              min="0"
              required
            />
          </label>

          <label className="field">
            <span>Parking spaces</span>
            <input
              type="number"
              name="parking"
              value={formData.parking}
              onChange={handleChange}
              min="0"
              required
            />
          </label>

          <label className="field">
            <span>Furnishing Status</span>
            <select
              name="furnished"
              value={formData.furnished}
              onChange={handleChange}
              required
            >
              {FURNISHED_OPTIONS.map((option) => (
                <option key={option} value={option}>
                  {option}
                </option>
              ))}
            </select>
          </label>

          <label className="field">
            <span>Completion Year (optional)</span>
            <input
              type="number"
              name="completion_year"
              value={formData.completion_year}
              onChange={handleChange}
              min="1950"
              max="2100"
              placeholder="e.g. 2018"
            />
          </label>
        </div>

        <button type="submit" className="submit-button" disabled={isSubmitting}>
          {isSubmitting ? 'Calculating...' : 'Predict Rent'}
        </button>
      </form>

      {isSubmitting && <p className="status-message">Calculating...</p>}

      {submitError && <p className="error-banner">{submitError}</p>}

      {prediction && (
        <div className="result-card">
          <h2>
            Estimated Monthly Rent: RM{' '}
            {prediction.predicted_rent.toLocaleString('en-MY', {
              minimumFractionDigits: 2,
              maximumFractionDigits: 2,
            })}
          </h2>

          {prediction.supporting_details && (
            <ul className="details-list">
              <li>Region: {prediction.region}</li>
              <li>Distance to mall: {prediction.supporting_details.dist_to_mall_km} km</li>
              <li>
                Distance to transit: {prediction.supporting_details.dist_to_transit_km} km
              </li>
              <li>
                Distance to school: {prediction.supporting_details.dist_to_school_km} km
              </li>
              <li>
                Distance to hospital: {prediction.supporting_details.dist_to_hospital_km} km
              </li>
            </ul>
          )}
        </div>
      )}
    </div>
  )
}

export default PredictionForm

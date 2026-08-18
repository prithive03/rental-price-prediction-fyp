import { useEffect, useRef, useState } from 'react'
import './PredictionForm.css'

// Base URL of the FastAPI backend. Centralized here so it only needs to
// change in one place if the backend ever runs somewhere else.
const API_BASE_URL = 'http://127.0.0.1:8000'

const GOOGLE_MAPS_API_KEY = import.meta.env.VITE_GOOGLE_MAPS_API_KEY

// These must exactly match the categories the backend/model were trained on.
// NOTE: "Others" is intentionally excluded - the backend rejects it as a
// valid property_type even though it exists in the training data.
const PROPERTY_TYPES = [
  'Apartment',
  'Condominium',
  'Duplex',
  'Flat',
  'Service Residence',
  'Soho',
  'Studio',
  'Townhouse Condo',
]

const FURNISHED_OPTIONS = ['Fully Furnished', 'Partially Furnished', 'Not Furnished']

// The 19 facility booleans the backend accepts, paired with a readable label.
const FACILITY_FIELDS = [
  ['has_security', 'Security'],
  ['has_parking', 'Parking'],
  ['has_playground', 'Playground'],
  ['has_swimming_pool', 'Swimming Pool'],
  ['has_gymnasium', 'Gymnasium'],
  ['has_lift', 'Lift'],
  ['has_minimart', 'Minimart'],
  ['has_barbeque_area', 'Barbeque Area'],
  ['has_jogging_track', 'Jogging Track'],
  ['has_multipurpose_hall', 'Multipurpose Hall'],
  ['has_sauna', 'Sauna'],
  ['has_tennis_court', 'Tennis Court'],
  ['has_squash_court', 'Squash Court'],
  ['has_club_house', 'Club House'],
  ['has_cooking_allowed', 'Cooking Allowed'],
  ['has_air_cond', 'Air Conditioning'],
  ['has_near_ktm_lrt', 'Near KTM/LRT'],
  ['has_washing_machine', 'Washing Machine'],
  ['has_internet', 'Internet'],
]

// Labels + display order for the amenities list returned by /predict.
const AMENITY_LABELS = {
  mall: 'Nearest Mall',
  transit: 'Nearest Transit',
  school: 'Nearest School',
  hospital: 'Nearest Hospital',
  convenience: 'Nearest Convenience Store',
}

// Google's Nearby Search pagination hard-caps at 60 results (3 pages x 20).
// A count at that cap means "at least 60", not "exactly 60".
const AMENITY_COUNT_CAP = 60

// Default map view before any address is picked - centered on KLCC, since
// predictions are only supported within the Klang Valley anyway.
const DEFAULT_MAP_CENTER = { lat: 3.1579, lng: 101.7116 }
const DEFAULT_MAP_ZOOM = 11
const SELECTED_MAP_ZOOM = 16

// The values a fresh, empty form should start with.
const INITIAL_FORM_DATA = {
  address: '',
  latitude: null,
  longitude: null,
  property_type: PROPERTY_TYPES[0],
  rooms: '',
  bathroom: '',
  parking: '',
  size_sqft: '',
  furnished: FURNISHED_OPTIONS[0],
  completion_year: '',
  ...Object.fromEntries(FACILITY_FIELDS.map(([key]) => [key, false])),
}

// Turns the various error shapes FastAPI can send back into one readable string.
// - 400 (region guard / bad address) -> { detail: "some string" }
// - 422 (validation)                 -> { detail: [{ loc: [...], msg: "...", ... }, ...] }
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

function formatCurrency(value) {
  return value.toLocaleString('en-MY', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })
}

function formatAmenityCount(count) {
  return count >= AMENITY_COUNT_CAP ? `${AMENITY_COUNT_CAP}+` : String(count)
}

// Loads the Maps JavaScript API exactly once (module-level cache), even
// across React StrictMode's double-invoked effects or multiple mounts.
// Uses Google's official dynamic bootstrap loader, which defines
// `google.maps.importLibrary`.
let googleMapsLoadPromise = null

function loadGoogleMaps(apiKey) {
  if (googleMapsLoadPromise) {
    return googleMapsLoadPromise
  }

  googleMapsLoadPromise = new Promise((resolve, reject) => {
    if (window.google?.maps?.importLibrary) {
      resolve(window.google.maps)
      return
    }

    // Official Google-provided inline bootstrap snippet (defines google.maps.importLibrary).
    /* eslint-disable */
    ;(g => {var h,a,k,p="The Google Maps JavaScript API",c="google",l="importLibrary",q="__ib__",m=document,b=window;b=b[c]||(b[c]={});var d=b.maps||(b.maps={}),r=new Set,e=new URLSearchParams,u=()=>h||(h=new Promise(async(f,n)=>{await (a=m.createElement("script"));e.set("libraries",[...r]+"");for(k in g)e.set(k.replace(/[A-Z]/g,t=>"_"+t[0].toLowerCase()),g[k]);e.set("callback",c+".maps."+q);a.src=`https://maps.${c}apis.com/maps/api/js?`+e;d[q]=f;a.onerror=()=>h=n(Error(p+" could not load."));a.nonce=m.querySelector("script[nonce]")?.nonce||"";m.head.append(a)}));d[l]?console.warn(p+" only loads once. Ignoring:",g):d[l]=(f,...n)=>r.add(f)&&u().then(()=>d[l](f,...n))})({key: apiKey, v: "weekly"})
    /* eslint-enable */

    Promise.all([window.google.maps.importLibrary('places'), window.google.maps.importLibrary('maps')])
      .then(() => resolve(window.google.maps))
      .catch(reject)
  })

  return googleMapsLoadPromise
}

// 'loading' | 'ready' | 'error'
function useGoogleMapsStatus(apiKey) {
  const [status, setStatus] = useState('loading')

  useEffect(() => {
    if (!apiKey) {
      setStatus('error')
      return
    }

    let cancelled = false
    loadGoogleMaps(apiKey)
      .then(() => {
        if (!cancelled) setStatus('ready')
      })
      .catch(() => {
        if (!cancelled) setStatus('error')
      })

    return () => {
      cancelled = true
    }
  }, [apiKey])

  return status
}

function PredictionForm() {
  const mapsStatus = useGoogleMapsStatus(GOOGLE_MAPS_API_KEY)

  // --- Form field state ---
  const [formData, setFormData] = useState(INITIAL_FORM_DATA)

  // --- Prediction request state ---
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [submitError, setSubmitError] = useState(null)

  // Separate from submitError: specifically means "no confirmed address
  // selection", shown right next to the address field rather than as a
  // generic banner, so the user knows exactly what to fix.
  const [addressError, setAddressError] = useState(null)

  // --- Map / Autocomplete DOM refs ---
  const autocompleteContainerRef = useRef(null)
  const mapContainerRef = useRef(null)

  // Mount the map + the gmp-place-autocomplete widget once the Maps JS API
  // is ready. The widget is a web component (not a React component), so it's
  // created and wired up imperatively, and its result is copied into React
  // state on selection - the widget itself is left uncontrolled.
  useEffect(() => {
    if (mapsStatus !== 'ready') return

    const autocompleteContainer = autocompleteContainerRef.current
    const mapContainer = mapContainerRef.current
    let cancelled = false

    const map = new window.google.maps.Map(mapContainer, {
      center: DEFAULT_MAP_CENTER,
      zoom: DEFAULT_MAP_ZOOM,
      mapTypeControl: false,
      streetViewControl: false,
      fullscreenControl: false,
    })

    const marker = new window.google.maps.Marker({ map, visible: false })

    const autocompleteElement = document.createElement('gmp-place-autocomplete')
    autocompleteElement.placeholder = 'Search for an address in Kuala Lumpur or Selangor...'
    autocompleteElement.includedRegionCodes = ['my']
    autocompleteContainer.appendChild(autocompleteElement)

    async function handleSelect({ placePrediction }) {
      const place = placePrediction.toPlace()
      await place.fetchFields({ fields: ['displayName', 'formattedAddress', 'location'] })

      if (cancelled || !place.location) return

      const latitude = place.location.lat()
      const longitude = place.location.lng()
      const address = place.formattedAddress || place.displayName || ''

      setFormData((previous) => ({ ...previous, address, latitude, longitude }))
      setAddressError(null)

      const position = { lat: latitude, lng: longitude }
      marker.setPosition(position)
      marker.setVisible(true)
      map.panTo(position)
      map.setZoom(SELECTED_MAP_ZOOM)
    }

    // Fires on every keystroke, but NOT when a suggestion is selected
    // (gmp-select fires alone, with no accompanying input event) - confirmed
    // by tracing real events from the widget. So this only ever runs when
    // the user is editing the text after a prior confirmed selection,
    // which is exactly when that stale lat/lng must be invalidated.
    function handleInput() {
      setFormData((previous) => ({ ...previous, address: '', latitude: null, longitude: null }))
      setAddressError(null)
      marker.setVisible(false)
    }

    autocompleteElement.addEventListener('gmp-select', handleSelect)
    autocompleteElement.addEventListener('input', handleInput)

    return () => {
      cancelled = true
      autocompleteElement.removeEventListener('gmp-select', handleSelect)
      autocompleteElement.removeEventListener('input', handleInput)
      autocompleteContainer.removeChild(autocompleteElement)
      marker.setMap(null)
    }
  }, [mapsStatus])

  // Single change handler shared by every input/select/checkbox, keyed by `name`.
  function handleChange(event) {
    const { name, value, type, checked } = event.target
    setFormData((previous) => ({ ...previous, [name]: type === 'checkbox' ? checked : value }))
  }

  async function handleSubmit(event) {
    event.preventDefault()

    if (formData.latitude === null || formData.longitude === null) {
      setAddressError('Please select an address from the suggestions before submitting.')
      return
    }

    setIsSubmitting(true)
    setSubmitError(null)
    setAddressError(null)
    setPrediction(null)

    // Build the JSON body expected by POST /predict, converting the number
    // inputs from strings (what HTML inputs always give you) to numbers.
    // completion_year is optional, so it's only included if the user typed one.
    const payload = {
      address: formData.address,
      latitude: formData.latitude,
      longitude: formData.longitude,
      property_type: formData.property_type,
      rooms: Number(formData.rooms),
      bathroom: Number(formData.bathroom),
      parking: Number(formData.parking),
      size_sqft: Number(formData.size_sqft),
      furnished: formData.furnished,
      ...(formData.completion_year !== ''
        ? { completion_year: Number(formData.completion_year) }
        : {}),
      ...Object.fromEntries(FACILITY_FIELDS.map(([key]) => [key, formData[key]])),
    }

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })

      const body = await response.json()

      if (!response.ok) {
        // Covers the Klang-Valley region guard (400) the same way as any
        // other error - the backend's detail message is already clear and
        // friendly on its own.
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
        Search for an address, fill in the property details, and get an estimated monthly rent.
      </p>

      <form className="prediction-form" onSubmit={handleSubmit}>
        <div className="address-section">
          <label className="field-label" htmlFor="address-search">
            Address
          </label>

          {mapsStatus === 'error' && (
            <p className="error-banner">
              Could not load Google Maps. Check VITE_GOOGLE_MAPS_API_KEY in frontend/.env and
              your internet connection.
            </p>
          )}
          {mapsStatus === 'loading' && <p className="status-message">Loading map...</p>}

          <div id="address-search" ref={autocompleteContainerRef} className="autocomplete-container" />
          <div ref={mapContainerRef} className="map-container" />

          {formData.address && <p className="selected-address">Selected: {formData.address}</p>}
          {addressError && <p className="error-banner address-error">{addressError}</p>}
        </div>

        <div className="form-grid">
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
              max={new Date().getFullYear()}
              placeholder="e.g. 2018"
            />
          </label>
        </div>

        <div className="facilities-section">
          <h3>Facilities</h3>
          <div className="facilities-grid">
            {FACILITY_FIELDS.map(([key, label]) => (
              <label className="facility-checkbox" key={key}>
                <input
                  type="checkbox"
                  name={key}
                  checked={formData[key]}
                  onChange={handleChange}
                />
                <span>{label}</span>
              </label>
            ))}
          </div>
        </div>

        <button type="submit" className="submit-button" disabled={isSubmitting}>
          {isSubmitting ? 'Calculating...' : 'Predict Rent'}
        </button>
      </form>

      {isSubmitting && <p className="status-message">Calculating...</p>}

      {submitError && <p className="error-banner">{submitError}</p>}

      {prediction && (
        <div className="result-card">
          <p className="result-range-label">Estimated Monthly Rent Range</p>
          <h2 className="result-range">
            RM {formatCurrency(prediction.predicted_rent_low)} &ndash; RM{' '}
            {formatCurrency(prediction.predicted_rent_high)}
          </h2>
          <p className="result-midpoint">
            Estimated midpoint: RM {formatCurrency(prediction.predicted_rent)}
          </p>

          <ul className="details-list">
            <li>Region: {prediction.region}</li>
          </ul>

          <div className="amenities-grid">
            {prediction.amenities.map((amenity) => (
              <div className="amenity-card" key={amenity.type}>
                <span className="amenity-label">
                  {AMENITY_LABELS[amenity.type] ?? amenity.type}
                  {typeof amenity.count === 'number' &&
                    ` (${formatAmenityCount(amenity.count)} nearby)`}
                </span>
                <ol className="amenity-results">
                  {amenity.results.map((result, index) => (
                    <li key={`${result.name}-${index}`}>
                      <span className="amenity-name">{result.name}</span>
                      <span className="amenity-distance">{result.distance_km} km</span>
                    </li>
                  ))}
                </ol>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

export default PredictionForm

import { Image, KeyboardAvoidingView, Platform, ScrollView, StyleSheet, Text, TextInput, TouchableOpacity, View, ActivityIndicator } from 'react-native';
import { router } from 'expo-router';
import { SafeAreaView } from 'react-native-safe-area-context';
import { StatusBar } from 'expo-status-bar';
import { FIELDS, useFlow } from '../src/FlowContext';

export default function ReviewPage() {
  const { documentType, photo, previewPhoto, form, setForm, busy, message, recognizedText, submit, reset } = useFlow();
  return (
    <SafeAreaView style={s.safe} edges={['left', 'right', 'bottom']}>
      <StatusBar style="dark" />
      <KeyboardAvoidingView style={s.flex} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
        <ScrollView contentContainerStyle={s.page} keyboardShouldPersistTaps="handled">
          <Text style={s.eyebrow}>TINJAU HASIL PEMBACAAN</Text><Text style={s.title}>Periksa data{ '\n' }sebelum dikirim</Text><Text style={s.description}>Pastikan ejaan nama dan alamat sudah benar. Anda bisa mengubah setiap kolom.</Text>
          {(previewPhoto || photo) && <Image source={{ uri: previewPhoto || photo }} style={s.preview} resizeMode="contain" />}
          <View style={s.formHeading}><Text style={s.label}>DATA {documentType.toUpperCase()}</Text><Text style={s.badge}>✎ DAPAT DIEDIT</Text></View>
          {message ? <View style={s.notice}><Text style={s.noticeText}>{message}</Text></View> : null}
          {recognizedText ? <View style={s.rawText}><Text style={s.rawTextTitle}>Teks yang terbaca di perangkat</Text><Text selectable style={s.rawTextBody}>{recognizedText}</Text></View> : null}
          {busy && <View style={s.loading}><ActivityIndicator color="#137C68" /><Text style={s.loadingText}>Sedang memproses…</Text></View>}
          {FIELDS.map(({ key, label, placeholder, keyboardType, maxLength, multiline }) => <View key={key} style={s.field}><Text style={s.fieldLabel}>{label}</Text><TextInput value={form[key]} onChangeText={(value) => setForm((current) => ({ ...current, [key]: value }))} placeholder={placeholder} placeholderTextColor="#A1ACA9" keyboardType={keyboardType || 'default'} maxLength={maxLength} multiline={multiline} style={[s.input, multiline && s.multiline]} /></View>)}
          <TouchableOpacity style={[s.button, busy && s.disabled]} onPress={() => submit(() => { reset(); router.dismissAll(); })} disabled={busy}><Text style={s.buttonText}>{busy ? 'Memproses…' : 'Kirim data'}</Text><Text style={s.arrow}>→</Text></TouchableOpacity>
          <TouchableOpacity style={s.rescan} onPress={() => router.push('/camera')}><Text style={s.rescanText}>Ambil ulang foto</Text></TouchableOpacity>
          <Text style={s.privacy}>⌑  Pastikan persetujuan pemilik dokumen sudah diperoleh.</Text>
        </ScrollView>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({ safe: { flex: 1, backgroundColor: '#F6F8F7' }, flex: { flex: 1 }, page: { paddingHorizontal: 24, paddingTop: 20, paddingBottom: 34 }, eyebrow: { color: '#18836F', fontSize: 10, fontWeight: '800', letterSpacing: 1.5, marginBottom: 12 }, title: { color: '#1B2926', fontSize: 29, lineHeight: 36, fontWeight: '800' }, description: { color: '#72817C', fontSize: 14, lineHeight: 22, marginTop: 12 }, preview: { width: '100%', height: 180, borderRadius: 14, marginTop: 20, backgroundColor: '#E7ECEA' }, formHeading: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginTop: 25 }, label: { color: '#7F8C88', fontSize: 10, fontWeight: '800', letterSpacing: 1.2, marginBottom: 13 }, badge: { backgroundColor: '#E6F3EE', borderRadius: 10, paddingVertical: 5, paddingHorizontal: 8, color: '#137C68', fontSize: 9, fontWeight: '800', marginBottom: 13 }, notice: { borderRadius: 10, backgroundColor: '#EDF5F2', padding: 12, marginBottom: 14 }, noticeText: { color: '#42665D', fontSize: 12, lineHeight: 18 }, rawText: { backgroundColor: '#fff', borderColor: '#E0E7E4', borderWidth: 1, borderRadius: 11, padding: 12, marginBottom: 16 }, rawTextTitle: { color: '#53635E', fontSize: 11, fontWeight: '700', marginBottom: 7 }, rawTextBody: { color: '#72817C', fontSize: 11, lineHeight: 17 }, loading: { flexDirection: 'row', alignItems: 'center', gap: 8, marginBottom: 12 }, loadingText: { color: '#59746D', fontSize: 12 }, field: { marginBottom: 14 }, fieldLabel: { color: '#53635E', fontSize: 11, fontWeight: '700', marginBottom: 7 }, input: { minHeight: 48, borderWidth: 1, borderColor: '#E0E7E4', borderRadius: 11, backgroundColor: '#fff', paddingHorizontal: 13, color: '#25332F', fontSize: 14 }, multiline: { minHeight: 76, paddingTop: 12, textAlignVertical: 'top' }, button: { height: 54, marginTop: 12, backgroundColor: '#137C68', borderRadius: 14, alignItems: 'center', justifyContent: 'center' }, disabled: { opacity: 0.65 }, buttonText: { color: '#fff', fontWeight: '700', fontSize: 14 }, arrow: { color: '#fff', fontSize: 19, position: 'absolute', right: 18, top: 13 }, rescan: { alignItems: 'center', padding: 14 }, rescanText: { color: '#137C68', fontWeight: '700', fontSize: 13 }, privacy: { color: '#82908B', fontSize: 10, textAlign: 'center', marginTop: 5 } });

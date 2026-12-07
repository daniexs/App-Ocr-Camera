import { StatusBar } from 'expo-status-bar';
import { router } from 'expo-router';
import { SafeAreaView } from 'react-native-safe-area-context';
import { ScrollView, StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { useFlow } from '../src/FlowContext';

export default function DocumentPage() {
  const { documentType, setDocumentType } = useFlow();
  return (
    <SafeAreaView style={s.safe} edges={['left', 'right', 'bottom']}>
      <StatusBar style="dark" />
      <ScrollView contentContainerStyle={s.page}>
        <View style={s.header}><View style={s.brand}><Text style={s.brandText}>▣</Text></View><View style={s.secure}><Text style={s.secureTitle}>● DATA AMAN</Text><Text style={s.caption}>PENDUKUNG KREDIT</Text></View></View>
        <Text style={s.eyebrow}>VERIFIKASI IDENTITAS</Text>
        <Text style={s.title}>Mulai dengan{ '\n' }dokumen identitas</Text>
        <Text style={s.description}>Ambil foto KTP atau kartu keluarga. Periksa kembali hasil bacaan sebelum mengirimnya.</Text>
        <Text style={s.label}>PILIH JENIS DOKUMEN</Text>
        <View style={s.row}>{['KTP', 'Kartu Keluarga'].map((type) => <TouchableOpacity key={type} style={[s.card, type === documentType && s.cardSelected]} onPress={() => setDocumentType(type)}><Text style={s.docIcon}>{type === 'KTP' ? '▤' : '▥'}</Text><Text style={[s.cardTitle, type === documentType && s.selected]}>{type}</Text><Text style={s.cardSub}>{type === 'KTP' ? 'Kartu Tanda Penduduk' : 'Kartu Keluarga'}</Text><Text style={s.radio}>{type === documentType ? '●' : '○'}</Text></TouchableOpacity>)}</View>
        <View style={s.tip}><Text style={s.tipTitle}>Tips hasil scan yang baik</Text><Text style={s.tipText}>Letakkan dokumen di permukaan datar dengan pencahayaan cukup.</Text></View>
        <TouchableOpacity style={s.button} onPress={() => router.push('/camera')}><Text style={s.buttonText}>Buka kamera</Text><Text style={s.arrow}>→</Text></TouchableOpacity>
        <Text style={s.privacy}>⌑  Data identitas hanya digunakan untuk proses pengajuan kredit.</Text>
      </ScrollView>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({
  safe: { flex: 1, backgroundColor: '#F6F8F7' }, page: { paddingHorizontal: 24, paddingBottom: 34 }, header: { height: 68, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginBottom: 28 }, brand: { width: 42, height: 42, borderRadius: 13, backgroundColor: '#137C68', alignItems: 'center', justifyContent: 'center' }, brandText: { color: '#fff', fontSize: 23 }, secure: { alignItems: 'flex-end' }, secureTitle: { color: '#137C68', fontWeight: '800', fontSize: 10 }, caption: { color: '#9AA7A3', fontSize: 9, fontWeight: '700', letterSpacing: 1.3, marginTop: 5 }, eyebrow: { color: '#18836F', fontSize: 10, fontWeight: '800', letterSpacing: 1.5, marginBottom: 12 }, title: { color: '#1B2926', fontSize: 31, lineHeight: 37, fontWeight: '800' }, description: { color: '#72817C', fontSize: 14, lineHeight: 22, marginTop: 12, marginBottom: 30 }, label: { color: '#7F8C88', fontSize: 10, fontWeight: '800', letterSpacing: 1.2, marginBottom: 13 }, row: { flexDirection: 'row', gap: 12 }, card: { flex: 1, minHeight: 144, backgroundColor: '#fff', borderWidth: 1, borderColor: '#E5EBE8', borderRadius: 16, padding: 14 }, cardSelected: { borderColor: '#18836F', backgroundColor: '#F1F8F5' }, docIcon: { color: '#137C68', fontSize: 22 }, cardTitle: { marginTop: 11, color: '#263430', fontSize: 14, fontWeight: '700' }, selected: { color: '#137C68' }, cardSub: { marginTop: 4, color: '#8A9692', fontSize: 10 }, radio: { position: 'absolute', right: 13, top: 13, color: '#18836F', fontSize: 15 }, tip: { marginTop: 20, padding: 15, borderRadius: 14, backgroundColor: '#EDF5F2' }, tipTitle: { color: '#27564B', fontWeight: '700', fontSize: 12 }, tipText: { color: '#6E8780', fontSize: 11, lineHeight: 17, marginTop: 4 }, button: { height: 54, marginTop: 26, backgroundColor: '#137C68', borderRadius: 14, alignItems: 'center', justifyContent: 'center' }, buttonText: { color: '#fff', fontWeight: '700', fontSize: 14 }, arrow: { color: '#fff', fontSize: 19, position: 'absolute', right: 18, top: 13 }, privacy: { color: '#82908B', fontSize: 10, textAlign: 'center', marginTop: 17 },
});
